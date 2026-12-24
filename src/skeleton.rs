//!
//! Skeleton data structure definition.
//!

use bimap::BiHashMap;
use glam_ext::Transform3A;
use std::alloc::{self, Layout};
use std::hint::unlikely;
use std::io::Read;
use std::{mem, slice};

use crate::archive::Archive;
use crate::base::{DeterministicState, OzzError, OzzIndex, SKELETON_MAX_JOINTS, SKELETON_NO_PARENT};
use crate::math::SoaTransform;

/// Rexported `BiHashMap` in bimap crate.
pub type JointHashMap = BiHashMap<String, i16, DeterministicState, DeterministicState>;

///
/// This runtime skeleton data structure provides a const-only access to joint
/// hierarchy, joint names and rest-pose.
///
/// Joint names, rest-poses and hierarchy information are all stored in separate
/// arrays of data (as opposed to joint structures for the SkeletonRaw), in order
/// to closely match with the way runtime algorithms use them. Joint hierarchy is
/// packed as an array of parent joint indices (16 bits), stored in depth-first
/// order. This is enough to traverse the whole joint hierarchy. Use
/// iter_depth_first() to implement a depth-first traversal utility.
///
#[derive(Debug)]
pub struct Skeleton {
    size: usize,
    num_joints: u32,
    num_soa_joints: u32,
    joint_rest_poses: *mut SoaTransform,
    joint_names: JointHashMap,
    joint_parents: *mut i16,
}

unsafe impl Send for Skeleton {}
unsafe impl Sync for Skeleton {}

impl Drop for Skeleton {
    fn drop(&mut self) {
        if !self.joint_rest_poses.is_null() {
            if self.size != 0 {
                unsafe {
                    let layout = Layout::from_size_align(self.size, mem::align_of::<SoaTransform>())
                        .expect("Skeleton drop layout invalid");
                    alloc::dealloc(self.joint_rest_poses as *mut u8, layout);
                }
            }
            self.joint_rest_poses = std::ptr::null_mut();
            self.joint_parents = std::ptr::null_mut();
        }
    }
}

/// Skeleton meta in `Archive`.
#[derive(Debug)]
pub struct SkeletonMeta {
    pub version: u32,
    pub num_joints: u32,
    pub joint_names: JointHashMap,
    pub joint_parents: Vec<i16>,
}

#[derive(Debug, Default, Clone)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(not(feature = "serde"), allow(dead_code))]
pub(crate) struct SkeletonRaw {
    pub joint_rest_poses: Vec<SoaTransform>,
    pub joint_parents: Vec<i16>,
    pub joint_names: JointHashMap,
}

impl Skeleton {
    /// `Skeleton` resource file tag for `Archive`.
    #[inline]
    pub fn tag() -> &'static str {
        "ozz-skeleton"
    }

    /// `Skeleton` resource file version for `Archive`.
    #[inline]
    pub fn version() -> u32 {
        2
    }

    /// Reads a `SkeletonMeta` from a reader.
    ///
    /// `with_joints` also reads joint names and parents into the meta.
    pub fn read_meta(archive: &mut Archive<impl Read>, with_joints: bool) -> Result<SkeletonMeta, OzzError> {
        if archive.read_tag()? != Self::tag() {
            return Err(OzzError::InvalidTag);
        }
        if archive.read_version()? != Self::version() {
            return Err(OzzError::InvalidVersion);
        }

        let num_joints: u32 = archive.read()?;
        if num_joints > SKELETON_MAX_JOINTS as u32 {
            return Err(OzzError::InvalidResource);
        }
        if num_joints == 0 || !with_joints {
            return Ok(SkeletonMeta {
                version: Self::version(),
                num_joints,
                joint_names: BiHashMap::with_hashers(DeterministicState::new(), DeterministicState::new()),
                joint_parents: Vec::new(),
            });
        }

        let _char_count: u32 = archive.read()?;
        let mut joint_names = BiHashMap::with_capacity_and_hashers(
            num_joints as usize,
            DeterministicState::new(),
            DeterministicState::new(),
        );
        for idx in 0..num_joints {
            joint_names.insert(archive.read::<String>()?, idx as i16);
        }
        if joint_names.len() != num_joints as usize {
            return Err(OzzError::InvalidResource);
        }

        let joint_parents: Vec<i16> = archive.read_vec(num_joints as usize)?;

        Ok(SkeletonMeta {
            version: Self::version(),
            num_joints,
            joint_names,
            joint_parents,
        })
    }

    /// Reads a `Skeleton` from a reader.
    ///
    /// Uses joint data from `meta` if present, otherwise reads it from the archive.
    pub fn from_archive_with_meta(archive: &mut Archive<impl Read>, meta: SkeletonMeta) -> Result<Skeleton, OzzError> {
        if meta.num_joints > SKELETON_MAX_JOINTS as u32 {
            return Err(OzzError::InvalidResource);
        }
        if meta.num_joints == 0 {
            return Ok(Skeleton::new(&meta));
        }

        let has_joints = !meta.joint_names.is_empty();
        let mut skeleton = Skeleton::new(&meta);

        if has_joints {
            if meta.joint_names.len() != skeleton.num_joints() || meta.joint_parents.len() != skeleton.num_joints() {
                return Err(OzzError::InvalidResource);
            }
            skeleton.joint_names = meta.joint_names;
            skeleton.joint_parents_mut().copy_from_slice(&meta.joint_parents);
        } else {
            let _char_count: u32 = archive.read()?;
            for idx in 0..skeleton.num_joints() {
                skeleton.joint_names.insert(archive.read::<String>()?, idx as i16);
            }
            if skeleton.joint_names().len() != skeleton.num_joints() {
                // Duplicate joint names collapse in the name map.
                return Err(OzzError::InvalidResource);
            }
            archive.read_slice(skeleton.joint_parents_mut())?;
        }

        skeleton.validate_parents()?;
        archive.read_slice(skeleton.joint_rest_poses_mut())?;
        Ok(skeleton)
    }

    /// Reads a `Skeleton` from a reader.
    pub fn from_archive(archive: &mut Archive<impl Read>) -> Result<Skeleton, OzzError> {
        let meta = Skeleton::read_meta(archive, false)?;
        Skeleton::from_archive_with_meta(archive, meta)
    }

    /// Reads a `Skeleton` from a file.
    #[cfg(not(feature = "wasm"))]
    pub fn from_path<P: AsRef<std::path::Path>>(path: P) -> Result<Skeleton, OzzError> {
        let mut archive = Archive::from_path_buffered(path)?;
        Skeleton::from_archive(&mut archive)
    }

    // Only for wasm test in NodeJS environment.
    #[cfg(all(feature = "wasm", feature = "nodejs"))]
    pub fn from_path(path: &str) -> Result<Skeleton, OzzError> {
        let mut archive = Archive::from_path(path)?;
        Skeleton::from_archive(&mut archive)
    }

    #[cfg_attr(not(feature = "serde"), allow(dead_code))]
    pub(crate) fn from_raw(raw: &SkeletonRaw) -> Skeleton {
        let mut skeleton = Skeleton::new(&SkeletonMeta {
            version: Self::version(),
            num_joints: raw.joint_parents.len() as u32,
            joint_names: BiHashMap::default(),
            joint_parents: Vec::new(),
        });
        skeleton.joint_rest_poses_mut().copy_from_slice(&raw.joint_rest_poses);
        skeleton.joint_parents_mut().copy_from_slice(&raw.joint_parents);
        skeleton.joint_names = raw.joint_names.clone();
        skeleton
    }

    #[cfg_attr(not(feature = "serde"), allow(dead_code))]
    pub(crate) fn to_raw(&self) -> SkeletonRaw {
        SkeletonRaw {
            joint_rest_poses: self.joint_rest_poses().to_vec(),
            joint_parents: self.joint_parents().to_vec(),
            joint_names: self.joint_names().clone(),
        }
    }

    fn new(meta: &SkeletonMeta) -> Skeleton {
        let mut skeleton = Skeleton {
            size: 0,
            num_joints: meta.num_joints,
            num_soa_joints: meta.num_joints.div_ceil(4),
            joint_rest_poses: std::ptr::null_mut(),
            joint_parents: std::ptr::null_mut(),
            joint_names: BiHashMap::with_capacity_and_hashers(
                meta.num_joints as usize,
                DeterministicState::new(),
                DeterministicState::new(),
            ),
        };

        const ALIGN: usize = mem::align_of::<SoaTransform>();
        skeleton.size =
            mem::size_of::<SoaTransform>() * skeleton.num_soa_joints() + mem::size_of::<i16>() * skeleton.num_joints();

        unsafe {
            let mut ptr = if skeleton.size == 0 {
                std::ptr::NonNull::<SoaTransform>::dangling().as_ptr() as *mut u8
            } else {
                let layout =
                    Layout::from_size_align(skeleton.size, ALIGN).expect("Skeleton allocation layout invalid");
                let ptr = alloc::alloc_zeroed(layout);
                if ptr.is_null() {
                    alloc::handle_alloc_error(layout);
                }
                ptr
            };

            skeleton.joint_rest_poses = ptr as *mut SoaTransform;
            ptr = ptr.add(mem::size_of::<SoaTransform>() * skeleton.num_soa_joints());
            skeleton.joint_parents = ptr as *mut i16;
            ptr = ptr.add(mem::size_of::<i16>() * skeleton.num_joints());

            debug_assert_eq!(ptr, (skeleton.joint_rest_poses as *mut u8).add(skeleton.size));
        }
        skeleton
    }

    fn validate_parents(&self) -> Result<(), OzzError> {
        for (idx, &parent) in self.joint_parents().iter().enumerate() {
            let parent = parent as i32;
            if parent != SKELETON_NO_PARENT && (parent < 0 || parent as usize >= idx) {
                return Err(OzzError::InvalidResource);
            }
        }
        Ok(())
    }
}

impl Skeleton {
    /// Gets the number of joints of `Skeleton`.
    #[inline]
    pub fn num_joints(&self) -> usize {
        self.num_joints as usize
    }

    /// Gets the number of joints of `Skeleton` (aligned to 4 * SoA).
    #[inline]
    pub fn num_aligned_joints(&self) -> usize {
        (self.num_joints() + 3) & !0x3
    }

    /// Gets the number of soa elements matching the number of joints of `Skeleton`.
    /// This value is useful to allocate SoA runtime data structures.
    #[inline]
    pub fn num_soa_joints(&self) -> usize {
        self.num_soa_joints as usize
    }

    /// Gets a joint's local-space rest pose.
    ///
    /// * `joint` - Joint index, in range [0, num_joints).
    #[inline]
    pub fn joint_rest_pose(&self, joint: impl OzzIndex) -> Transform3A {
        let idx = joint.usize();
        assert!(idx < self.num_joints(), "Joint index out of range.");
        self.joint_rest_poses()[idx / 4].transform(idx % 4)
    }

    /// Gets joint's rest poses. Rest poses are stored in soa format.
    #[inline]
    pub fn joint_rest_poses(&self) -> &[SoaTransform] {
        unsafe { slice::from_raw_parts(self.joint_rest_poses, self.num_soa_joints()) }
    }

    #[inline]
    fn joint_rest_poses_mut(&mut self) -> &mut [SoaTransform] {
        unsafe { slice::from_raw_parts_mut(self.joint_rest_poses, self.num_soa_joints()) }
    }

    /// Gets joint's name map.
    #[inline]
    pub fn joint_names(&self) -> &JointHashMap {
        &self.joint_names
    }

    /// Gets joint's index by name.
    #[inline]
    pub fn joint_by_name(&self, name: &str) -> Option<i16> {
        self.joint_names.get_by_left(name).copied()
    }

    /// Gets joint's name by index.
    #[inline]
    pub fn name_by_joint(&self, index: i16) -> Option<&str> {
        self.joint_names.get_by_right(&index).map(|s| s.as_str())
    }

    /// Gets joint's parent indices range.
    #[inline]
    pub fn joint_parents(&self) -> &[i16] {
        unsafe { slice::from_raw_parts(self.joint_parents, self.num_joints()) }
    }

    fn joint_parents_mut(&mut self) -> &mut [i16] {
        unsafe { slice::from_raw_parts_mut(self.joint_parents, self.num_joints()) }
    }

    /// Gets joint's parent by index.
    #[inline]
    pub fn joint_parent(&self, idx: impl OzzIndex) -> i16 {
        self.joint_parents()[idx.usize()]
    }

    /// Test if a joint is a leaf.
    ///
    /// * `joint` - Joint index, in range [0, num_joints). Out of range joints are not leaves.
    ///   Joint is a leaf if it's the last joint, or next joint's parent isn't `joint`.
    #[inline]
    pub fn is_leaf(&self, joint: impl OzzIndex) -> bool {
        let idx = joint.usize();
        if unlikely(idx >= self.num_joints()) {
            return false;
        }
        let next = idx + 1;
        next == self.num_joints() || (self.joint_parents()[next] as i32 != joint.i32())
    }

    /// Iterates through the joint hierarchy in depth-first order.
    ///
    /// * `from` - The joint index to start from. If negative, the iteration starts from the root.
    /// * `f` - The function to call for each joint. The function takes arguments `(joint: i16, parent: i16)`.
    pub fn iter_depth_first<F>(&self, from: impl OzzIndex, mut f: F)
    where
        F: FnMut(i16, i16),
    {
        let mut i = if from.i32() < 0 { 0 } else { from.usize() };
        let mut process = i < self.num_joints();
        while process {
            f(i as i16, self.joint_parent(i));
            i += 1;
            process = i < self.num_joints() && (self.joint_parent(i) as i32 >= from.i32());
        }
    }

    /// Iterates through the joint hierarchy in reverse depth-first order.
    ///
    /// * `f` - The function to call for each joint. The function takes arguments `(joint: i16, parent: i16)`.
    pub fn iter_depth_first_reverse<F>(&self, mut f: F)
    where
        F: FnMut(i16, i16),
    {
        for i in (0..self.num_joints()).rev() {
            let parent = self.joint_parent(i);
            f(i as i16, parent);
        }
    }
}

#[cfg(feature = "rkyv")]
#[repr(C)]
#[derive(rkyv::Portable, bytecheck::CheckBytes)]
pub struct ArchivedSkeleton {
    pub num_joints: rkyv::primitive::ArchivedU32,
    pub joint_rest_poses: rkyv::vec::ArchivedVec<SoaTransform>,
    pub joint_names: rkyv::vec::ArchivedVec<rkyv::string::ArchivedString>,
    pub joint_parents: rkyv::vec::ArchivedVec<rkyv::primitive::ArchivedI16>,
}

#[cfg(feature = "rkyv")]
const _: () = {
    use crate::base::SliceRkyvExt;
    use rkyv::munge::munge;
    use rkyv::rancor::{fail, Fallible, Source};
    use rkyv::ser::{Allocator, Writer, WriterExt};
    use rkyv::vec::{ArchivedVec, VecResolver};
    use rkyv::{Archive, Deserialize, Place, Serialize};

    pub struct SkeletonResolver {
        joint_rest_poses: VecResolver,
        joint_names: VecResolver,
        joint_parents: VecResolver,
    }

    impl Archive for Skeleton {
        type Archived = ArchivedSkeleton;
        type Resolver = SkeletonResolver;

        fn resolve(&self, resolver: Self::Resolver, out: Place<Self::Archived>) {
            munge!(
                let ArchivedSkeleton {
                    num_joints,
                    joint_rest_poses,
                    joint_names,
                    joint_parents,
                } = out
            );
            self.num_joints.resolve((), num_joints);
            ArchivedVec::resolve_from_slice(self.joint_rest_poses(), resolver.joint_rest_poses, joint_rest_poses);
            ArchivedVec::resolve_from_len(self.joint_names().len(), resolver.joint_names, joint_names);
            ArchivedVec::resolve_from_slice(self.joint_parents(), resolver.joint_parents, joint_parents);
        }
    }

    impl<S> Serialize<S> for Skeleton
    where
        S: Fallible + Allocator + Writer + ?Sized,
        S::Error: Source,
    {
        fn serialize(&self, serializer: &mut S) -> Result<Self::Resolver, S::Error> {
            #[derive(Clone)]
            struct JointNamesIter<'t> {
                joint_names: &'t JointHashMap,
                counter: i16,
            }

            impl<'t> Iterator for JointNamesIter<'t> {
                type Item = &'t String;

                fn next(&mut self) -> Option<Self::Item> {
                    if self.counter < self.joint_names.len() as i16 {
                        let name = self.joint_names.get_by_right(&self.counter).unwrap();
                        self.counter += 1;
                        Some(name)
                    } else {
                        None
                    }
                }
            }

            impl<'t> ExactSizeIterator for JointNamesIter<'t> {
                fn len(&self) -> usize {
                    self.joint_names.len()
                }
            }

            let joint_names_iter = JointNamesIter {
                joint_names: self.joint_names(),
                counter: 0,
            };

            serializer.align_for::<SoaTransform>()?;
            Ok(SkeletonResolver {
                joint_rest_poses: ArchivedVec::serialize_from_slice(self.joint_rest_poses(), serializer)?,
                joint_names: ArchivedVec::serialize_from_iter::<String, _, _>(joint_names_iter, serializer)?,
                joint_parents: ArchivedVec::serialize_from_slice(self.joint_parents(), serializer)?,
            })
        }
    }

    impl<D: Fallible + ?Sized> Deserialize<Skeleton, D> for ArchivedSkeleton
    where
        D::Error: Source,
    {
        #[inline]
        fn deserialize(&self, deserializer: &mut D) -> Result<Skeleton, D::Error> {
            let num_joints = self.num_joints.to_native();
            if num_joints > SKELETON_MAX_JOINTS as u32 {
                fail!(OzzError::InvalidResource);
            }
            let mut skeleton = Skeleton::new(&SkeletonMeta {
                version: Skeleton::version(),
                num_joints,
                joint_names: BiHashMap::default(),
                joint_parents: Vec::new(),
            });

            if self.joint_rest_poses.len() != skeleton.joint_rest_poses_mut().len()
                || self.joint_names.len() != num_joints as usize
            {
                fail!(OzzError::InvalidResource);
            }
            skeleton
                .joint_rest_poses_mut()
                .copy_from_slice(self.joint_rest_poses.as_slice());

            skeleton.joint_names = JointHashMap::with_capacity_and_hashers(
                self.joint_names.len(),
                DeterministicState::new(),
                DeterministicState::new(),
            );
            for (idx, joint) in self.joint_names.iter().enumerate() {
                skeleton.joint_names.insert(joint.to_string(), idx as i16);
            }
            if skeleton.joint_names.len() != num_joints as usize {
                // Duplicate joint names collapse in the name map: same invariant
                // as the native archive path.
                fail!(OzzError::InvalidResource);
            }

            skeleton
                .joint_parents_mut()
                .copy_from_deserialize(deserializer, &self.joint_parents)?;
            if let Err(err) = skeleton.validate_parents() {
                fail!(err);
            }
            Ok(skeleton)
        }
    }
};

#[cfg(feature = "serde")]
const _: () = {
    use serde::{Deserialize, Deserializer, Serialize, Serializer};

    impl Serialize for Skeleton {
        fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            let raw = self.to_raw();
            raw.serialize(serializer)
        }
    }

    impl<'de> Deserialize<'de> for Skeleton {
        fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Skeleton, D::Error> {
            let raw = SkeletonRaw::deserialize(deserializer)?;
            let num_joints = raw.joint_parents.len();
            if num_joints > SKELETON_MAX_JOINTS as usize
                || raw.joint_rest_poses.len() != num_joints.div_ceil(4)
                || raw.joint_names.len() != num_joints
            {
                return Err(serde::de::Error::custom(
                    "skeleton rest poses/parents/names are inconsistent",
                ));
            }
            let skeleton = Skeleton::from_raw(&raw);
            skeleton
                .validate_parents()
                .map_err(|e| serde::de::Error::custom(e.to_string()))?;
            Ok(skeleton)
        }
    }
};

#[cfg(test)]
mod tests {
    use std::simd::prelude::*;
    use wasm_bindgen_test::*;

    use super::*;
    use crate::math::{SoaQuat, SoaVec3};

    #[test]
    #[wasm_bindgen_test]
    fn test_skeleton_validation() {
        // 0-joint empty skeleton archive (little-endian: endian tag, "ozz-skeleton\0", version=2, num_joints=0).
        let mut buf = Vec::new();
        buf.push(1u8);
        buf.extend_from_slice(b"ozz-skeleton\0");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes());
        let mut archive = Archive::from_vec(buf).unwrap();
        let empty = Skeleton::from_archive(&mut archive).unwrap();
        assert_eq!(empty.num_joints(), 0);
        assert!(empty.joint_parents().is_empty());
        assert!(empty.joint_rest_poses().is_empty());

        // Exceeding SKELETON_MAX_JOINTS must fail.
        let mut buf = Vec::new();
        buf.push(1u8);
        buf.extend_from_slice(b"ozz-skeleton\0");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&(SKELETON_MAX_JOINTS as u32 + 1).to_le_bytes());
        let mut archive = Archive::from_vec(buf).unwrap();
        assert!(Skeleton::from_archive(&mut archive).unwrap_err().is_invalid_resource());

        // Mismatched meta passed to from_archive_with_meta must return Err instead of panicking.
        let mut names = JointHashMap::with_hashers(DeterministicState::new(), DeterministicState::new());
        names.insert("root".to_string(), 0);
        let bad_meta = SkeletonMeta {
            version: Skeleton::version(),
            num_joints: 2,
            joint_names: names,
            joint_parents: vec![-1],
        };
        let mut archive = Archive::from_vec(vec![1u8]).unwrap();
        assert!(Skeleton::from_archive_with_meta(&mut archive, bad_meta)
            .unwrap_err()
            .is_invalid_resource());

        // Invalid parent topology must be rejected.
        let mut bad_skel = rest_pose_test_skeleton();
        bad_skel.joint_parents_mut()[1] = 2; // parent >= idx
        assert!(bad_skel.validate_parents().unwrap_err().is_invalid_resource());
        bad_skel.joint_parents_mut()[1] = -2; // invalid negative parent
        assert!(bad_skel.validate_parents().unwrap_err().is_invalid_resource());
    }

    #[allow(clippy::excessive_precision)]
    #[test]
    #[wasm_bindgen_test]
    fn test_read_skeleton() {
        let skeleton = Skeleton::from_path("./resource/playback/skeleton.ozz").unwrap();

        assert_eq!(skeleton.joint_rest_poses().len(), 17);
        assert_eq!(
            skeleton.joint_rest_poses()[0].translation,
            SoaVec3 {
                x: f32x4::from_array([-4.01047945e-10, 0.00000000, 0.0710870326, 0.110522307]),
                y: f32x4::from_array([1.04666960, 0.00000000, -8.79573781e-05, -7.82728166e-05]),
                z: f32x4::from_array([-0.0151103791, 0.00000000, 9.85883801e-08, -2.17094467e-10]),
            },
        );
        assert_eq!(
            skeleton.joint_rest_poses()[16].translation,
            SoaVec3 {
                x: f32x4::from_array([0.458143145, 0.117970668, 0.0849116519, 0.00000000]),
                y: f32x4::from_array([2.64545919e-09, 0.148304969, 0.00000000, 0.00000000]),
                z: f32x4::from_array([-4.97557555e-14, -7.47846236e-15, -1.77635680e-17, 0.00000000]),
            }
        );

        assert_eq!(
            skeleton.joint_rest_poses()[0].rotation,
            SoaQuat {
                x: f32x4::from_array([-0.500000000, -0.499999702, -1.41468570e-06, -3.05311332e-14]),
                y: f32x4::from_array([-0.500000000, -0.500000358, -6.93941161e-07, 1.70812796e-22]),
                z: f32x4::from_array([-0.500000000, -0.499999702, 0.000398159056, 1.08420217e-19]),
                w: f32x4::from_array([0.500000000, 0.500000358, 1.00000000, 1.00000000]),
            },
        );
        assert_eq!(
            skeleton.joint_rest_poses()[16].rotation,
            SoaQuat {
                x: f32x4::from_array([-2.20410801e-09, 4.11812209e-07, -6.55128745e-32, 0.00000000]),
                y: f32x4::from_array([4.60687737e-08, -4.11812152e-07, -1.30968591e-21, 0.00000000]),
                z: f32x4::from_array([0.0498105064, 0.707106829, -2.46519033e-32, 0.00000000]),
                w: f32x4::from_array([0.998758733, 0.707106769, 1.00000000, 1.00000000]),
            }
        );

        assert_eq!(
            skeleton.joint_rest_poses()[0].scale,
            SoaVec3 {
                x: f32x4::from_array([1.0, 1.0, 1.0, 1.0]),
                y: f32x4::from_array([1.0, 1.0, 1.0, 1.0]),
                z: f32x4::from_array([1.0, 1.0, 1.0, 1.0]),
            },
        );
        assert_eq!(
            skeleton.joint_rest_poses()[16].scale,
            SoaVec3 {
                x: f32x4::from_array([0.999999940, 1.0, 1.0, 1.0]),
                y: f32x4::from_array([0.999999940, 1.0, 1.0, 1.0]),
                z: f32x4::from_array([1.0, 1.0, 1.0, 1.0]),
            }
        );

        assert_eq!(skeleton.joint_parents().len(), 67);
        assert_eq!(skeleton.joint_parents()[0], -1);
        assert_eq!(skeleton.joint_parents()[66], 65);

        assert_eq!(skeleton.joint_names().len(), 67);
        assert_eq!(skeleton.joint_by_name("Hips"), Some(0));
        assert_eq!(skeleton.joint_by_name("Bip01 R Toe0Nub"), Some(66));
    }

    #[test]
    #[wasm_bindgen_test]
    fn test_read_meta_with_joints() {
        let expected = Skeleton::from_path("./resource/playback/skeleton.ozz").unwrap();

        // `read_meta(true)` already consumed names/parents; do not read them again.
        let mut archive = crate::archive::Archive::from_path("./resource/playback/skeleton.ozz").unwrap();
        let meta = Skeleton::read_meta(&mut archive, true).unwrap();
        let skeleton = Skeleton::from_archive_with_meta(&mut archive, meta).unwrap();

        assert_eq!(skeleton.joint_names(), expected.joint_names());
        assert_eq!(skeleton.joint_parents(), expected.joint_parents());
        assert_eq!(skeleton.joint_rest_poses(), expected.joint_rest_poses());
    }

    #[test]
    #[wasm_bindgen_test]
    fn test_is_leaf_bounds() {
        let skeleton = Skeleton::from_path("./resource/playback/skeleton.ozz").unwrap();
        let num_joints = skeleton.num_joints();
        assert!(skeleton.is_leaf(num_joints - 1), "last joint is a leaf");
        // Out of range joints used to panic with an out-of-bounds index, they are
        // simply not leaves.
        assert!(!skeleton.is_leaf(num_joints));
        assert!(!skeleton.is_leaf(num_joints + 10));
    }

    #[cfg(feature = "rkyv")]
    #[test]
    #[wasm_bindgen_test]
    fn test_rkyv_skeleton() {
        use rkyv::rancor::Error;

        let skeleton = Skeleton::from_path("./resource/playback/skeleton.ozz").unwrap();
        let buf = rkyv::to_bytes::<Error>(&skeleton).unwrap();
        let archived = rkyv::access::<ArchivedSkeleton, Error>(&buf).unwrap();
        let skeleton2: Skeleton = rkyv::deserialize::<_, Error>(archived).unwrap();

        assert_eq!(skeleton.joint_rest_poses(), skeleton2.joint_rest_poses());
        assert_eq!(skeleton.joint_parents(), skeleton2.joint_parents());
        assert_eq!(skeleton.joint_names(), skeleton2.joint_names());
    }

    #[cfg(feature = "serde")]
    #[test]
    #[wasm_bindgen_test]
    fn test_serde_skeleton() {
        use serde_json;

        let skeleton = Skeleton::from_path("./resource/blend/skeleton.ozz").unwrap();
        let json = serde_json::to_vec(&skeleton).unwrap();
        let skeleton2: Skeleton = serde_json::from_slice(&json).unwrap();

        assert_eq!(skeleton.joint_rest_poses(), skeleton2.joint_rest_poses());
        assert_eq!(skeleton.joint_parents(), skeleton2.joint_parents());
        assert_eq!(skeleton.joint_names(), skeleton2.joint_names());
    }

    fn rest_pose_test_skeleton() -> Skeleton {
        use glam::{Quat, Vec3};

        let rotation0 = Quat::from_axis_angle(Vec3::Y, core::f32::consts::FRAC_PI_2);
        let rotation1 = Quat::IDENTITY;
        let rotation2 = Quat::from_axis_angle(Vec3::Y, -core::f32::consts::PI);
        let rotation3 = Quat::IDENTITY;

        let rest_pose = SoaTransform::new(
            SoaVec3::new([1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]),
            SoaQuat::new(
                [rotation0.x, rotation1.x, rotation2.x, rotation3.x],
                [rotation0.y, rotation1.y, rotation2.y, rotation3.y],
                [rotation0.z, rotation1.z, rotation2.z, rotation3.z],
                [rotation0.w, rotation1.w, rotation2.w, rotation3.w],
            ),
            SoaVec3::new([2.0, 1.0, 1.0, 1.0], [2.0, 1.0, 1.0, 1.0], [2.0, 1.0, 1.0, 1.0]),
        );

        let mut joint_names = JointHashMap::with_hashers(DeterministicState::new(), DeterministicState::new());
        joint_names.insert("r0".to_string(), 0);
        joint_names.insert("j0".to_string(), 1);
        joint_names.insert("j1".to_string(), 2);

        Skeleton::from_raw(&SkeletonRaw {
            joint_rest_poses: vec![rest_pose],
            joint_parents: vec![-1, 0, 0],
            joint_names,
        })
    }

    #[test]
    #[wasm_bindgen_test]
    fn test_rest_pose_local_space() {
        use glam::{Quat, Vec3, Vec3A};

        let skeleton = rest_pose_test_skeleton();

        let rest_pose0 = skeleton.joint_rest_pose(0);
        assert_eq!(rest_pose0.translation, Vec3A::new(1.0, 0.0, 0.0));
        assert!(rest_pose0
            .rotation
            .abs_diff_eq(Quat::from_axis_angle(Vec3::Y, core::f32::consts::FRAC_PI_2), 1e-6));
        assert_eq!(rest_pose0.scale, Vec3A::splat(2.0));

        let rest_pose1 = skeleton.joint_rest_pose(1);
        assert_eq!(rest_pose1.translation, Vec3A::new(0.0, 1.0, 0.0));
        assert_eq!(rest_pose1.rotation, Quat::IDENTITY);
        assert_eq!(rest_pose1.scale, Vec3A::ONE);

        let rest_pose2 = skeleton.joint_rest_pose(2);
        assert_eq!(rest_pose2.translation, Vec3A::new(0.0, 0.0, 1.0));
        assert!(rest_pose2
            .rotation
            .abs_diff_eq(Quat::from_axis_angle(Vec3::Y, -core::f32::consts::PI), 1e-6));
        assert_eq!(rest_pose2.scale, Vec3A::ONE);
    }

    #[test]
    #[wasm_bindgen_test]
    fn test_joint_rest_poses_model_space() {
        use glam::Mat4;

        let skeleton = rest_pose_test_skeleton();
        let models = skeleton.joint_rest_poses_model_space();
        assert_eq!(models.len(), 3);

        let expected = [
            Mat4::from_cols_array(&[
                0.0, 0.0, -2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0,
            ]),
            Mat4::from_cols_array(&[
                0.0, 0.0, -2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 1.0,
            ]),
            Mat4::from_cols_array(&[
                0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 0.0, 0.0, -2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 1.0,
            ]),
        ];

        for (model, expected) in models.iter().zip(expected.iter()) {
            assert!(Mat4::abs_diff_eq(model, *expected, 1e-6));
        }
    }
}
