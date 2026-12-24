//!
//! Archive data structure definition.
//!

use glam::{Quat, Vec2, Vec3, Vec4};
#[cfg(not(feature = "wasm"))]
use std::fs::File;
#[cfg(not(feature = "wasm"))]
use std::io::BufReader;
use std::io::{Cursor, Read};
#[cfg(not(feature = "wasm"))]
use std::path::Path;
use std::{mem, slice};

use crate::base::OzzError;
use crate::endian::{Endian, SwapEndian};

/// Implements input archive concept used to load/de-serialize data.
/// Endianness conversions are automatically performed according to the Archive
/// and the native formats.
pub struct Archive<R: Read> {
    read: R,
    endian_swap: bool,
}

impl<R: Read> Archive<R> {
    /// Creates an `Archive` from a file.
    pub fn new(mut read: R) -> Result<Archive<R>, OzzError> {
        let mut endian_tag = [0u8; 1];
        read.read_exact(&mut endian_tag)?;
        let file_endian = Endian::from_tag(endian_tag[0]).ok_or(OzzError::InvalidTag)?;
        let native_endian = Endian::native();
        Ok(Archive {
            read,
            endian_swap: file_endian != native_endian,
        })
    }

    /// Does the endian need to be swapped.
    #[inline]
    pub fn endian_swap(&self) -> bool {
        self.endian_swap
    }

    /// Reads `T` from the archive.
    #[inline]
    pub fn read<T: ArchiveRead<T>>(&mut self) -> Result<T, OzzError> {
        T::read(self)
    }

    /// Reads `Vec<T>` from the archive.
    /// * `count` - The number of elements to read.
    #[inline]
    pub fn read_vec<T: ArchiveRead<T>>(&mut self, count: usize) -> Result<Vec<T>, OzzError> {
        T::read_vec(self, count)
    }

    /// Reads `[T]` from the archive into slice.
    /// * `buffer` - The buffer to read into.
    #[inline]
    pub fn read_slice<T: ArchiveRead<T>>(&mut self, buffer: &mut [T]) -> Result<(), OzzError> {
        T::read_slice(self, buffer)
    }

    /// Reads the tag of the archive.
    #[inline]
    pub fn read_tag(&mut self) -> Result<String, OzzError> {
        self.read::<String>()
    }

    /// Reads the version of the archive.
    #[inline]
    pub fn read_version(&mut self) -> Result<u32, OzzError> {
        self.read::<u32>()
    }

    /// Reads the tag and version of the archive.
    #[inline]
    pub fn read_tag_version(&mut self) -> Result<(String, u32), OzzError> {
        let tag = self.read::<String>()?;
        let version = self.read::<u32>()?;
        Ok((tag, version))
    }
}

#[cfg(not(feature = "wasm"))]
impl Archive<File> {
    /// Creates an `Archive` from a path.
    pub fn from_path<P: AsRef<Path>>(path: P) -> Result<Archive<File>, OzzError> {
        let file = File::open(path)?;
        Archive::new(file)
    }

    /// Creates an `Archive` from a file.
    pub fn from_file(file: File) -> Result<Archive<File>, OzzError> {
        Archive::new(file)
    }
}

#[cfg(not(feature = "wasm"))]
impl Archive<BufReader<File>> {
    /// Creates a buffered `Archive` from a path.
    pub fn from_path_buffered<P: AsRef<Path>>(path: P) -> Result<Archive<BufReader<File>>, OzzError> {
        let file = File::open(path)?;
        Archive::new(BufReader::new(file))
    }
}

impl Archive<Cursor<Vec<u8>>> {
    /// Creates an `Archive` from a `Vec<u8>`.
    pub fn from_vec(buf: Vec<u8>) -> Result<Archive<Cursor<Vec<u8>>>, OzzError> {
        let cursor = Cursor::new(buf);
        Archive::new(cursor)
    }

    /// Creates an `Archive` from a path.
    #[cfg(all(feature = "wasm", feature = "nodejs"))]
    pub fn from_path(path: &str) -> Result<Archive<Cursor<Vec<u8>>>, OzzError> {
        match crate::nodejs::read_file(path) {
            Ok(buf) => Archive::from_vec(buf),
            Err(_) => Err(OzzError::Unexpected),
        }
    }
}

impl Archive<Cursor<&[u8]>> {
    /// Creates an `Archive` from a `&[u8]`.
    pub fn from_slice(buf: &[u8]) -> Result<Archive<Cursor<&[u8]>>, OzzError> {
        let cursor = Cursor::new(buf);
        Archive::new(cursor)
    }
}

/// Implements `ArchiveRead` to read `T` from Archive.
pub trait ArchiveRead<T> {
    /// Reads `T` from the archive.
    fn read<R: Read>(archive: &mut Archive<R>) -> Result<T, OzzError>;

    /// Reads `Vec<T>` from the archive.
    /// * `count` - The number of elements to read.
    #[inline]
    fn read_vec<R: Read>(archive: &mut Archive<R>, count: usize) -> Result<Vec<T>, OzzError> {
        let mut buffer = Vec::new();
        // Cap initial preallocation so a truncated/malicious archive with a huge `count`
        // fails on EOF instead of allocating gigabytes upfront.
        let prealloc = count.min(4096);
        buffer.try_reserve(prealloc).map_err(|_| OzzError::InvalidResource)?;
        for _ in 0..count {
            buffer.push(Self::read(archive)?);
        }
        Ok(buffer)
    }

    /// Reads `[T]` from the archive into slice.
    /// * `buffer` - The buffer to read into.
    #[inline]
    fn read_slice<R: Read>(archive: &mut Archive<R>, buffer: &mut [T]) -> Result<(), OzzError> {
        for item in buffer.iter_mut() {
            *item = Self::read(archive)?;
        }
        Ok(())
    }
}

macro_rules! primitive_reader {
    ($type:ty) => {
        impl ArchiveRead<$type> for $type {
            #[inline]
            fn read<R: Read>(archive: &mut Archive<R>) -> Result<$type, OzzError> {
                let mut val: $type = Default::default();
                let size = mem::size_of::<$type>();
                let ptr = &mut val as *mut $type as *mut u8;
                archive
                    .read
                    .read_exact(unsafe { slice::from_raw_parts_mut(ptr, size) })?;
                match archive.endian_swap {
                    true => Ok(val.swap_endian()),
                    false => Ok(val),
                }
            }
        }
    };
}

primitive_reader!(u8);
primitive_reader!(i8);
primitive_reader!(u16);
primitive_reader!(i16);
primitive_reader!(u32);
primitive_reader!(i32);
primitive_reader!(u64);
primitive_reader!(i64);
primitive_reader!(f32);
primitive_reader!(f64);

impl ArchiveRead<bool> for bool {
    fn read<R: Read>(archive: &mut Archive<R>) -> Result<bool, OzzError> {
        match u8::read(archive)? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(OzzError::InvalidRepr),
        }
    }
}

impl ArchiveRead<Vec2> for Vec2 {
    #[inline]
    fn read<R: Read>(archive: &mut Archive<R>) -> Result<Vec2, OzzError> {
        let x = f32::read(archive)?;
        let y = f32::read(archive)?;
        Ok(Vec2::new(x, y))
    }
}

impl ArchiveRead<Vec3> for Vec3 {
    #[inline]
    fn read<R: Read>(archive: &mut Archive<R>) -> Result<Vec3, OzzError> {
        let x = f32::read(archive)?;
        let y = f32::read(archive)?;
        let z = f32::read(archive)?;
        Ok(Vec3::new(x, y, z))
    }
}

impl ArchiveRead<Vec4> for Vec4 {
    #[inline]
    fn read<R: Read>(archive: &mut Archive<R>) -> Result<Vec4, OzzError> {
        let x = f32::read(archive)?;
        let y = f32::read(archive)?;
        let z = f32::read(archive)?;
        let w = f32::read(archive)?;
        Ok(Vec4::new(x, y, z, w))
    }
}

impl ArchiveRead<Quat> for Quat {
    #[inline]
    fn read<R: Read>(archive: &mut Archive<R>) -> Result<Quat, OzzError> {
        let x = f32::read(archive)?;
        let y = f32::read(archive)?;
        let z = f32::read(archive)?;
        let w = f32::read(archive)?;
        Ok(Quat::from_xyzw(x, y, z, w))
    }
}

impl ArchiveRead<String> for String {
    #[inline]
    fn read<R: Read>(archive: &mut Archive<R>) -> Result<String, OzzError> {
        const MAX_LEN: usize = 1024 * 1024;

        let mut buffer = Vec::new();
        loop {
            let char = u8::read(archive)?;
            if char != 0 {
                buffer.push(char);
                if buffer.len() > MAX_LEN {
                    return Err(OzzError::InvalidResource);
                }
            } else {
                break;
            }
        }
        let text = String::from_utf8(buffer).map_err(|e| e.utf8_error())?;
        Ok(text)
    }
}

#[cfg(test)]
mod tests {
    use wasm_bindgen_test::*;

    use super::*;

    #[test]
    #[wasm_bindgen_test]
    fn test_archive_new() {
        let mut archive = Archive::from_path("./resource/playback/animation.ozz").unwrap();
        assert!(!archive.endian_swap);
        assert_eq!(archive.read_tag().unwrap(), "ozz-animation");
        assert_eq!(archive.read_version().unwrap(), 7);

        #[cfg(not(feature = "wasm"))]
        {
            let mut buffered = Archive::from_path_buffered("./resource/playback/animation.ozz").unwrap();
            assert!(!buffered.endian_swap);
            assert_eq!(buffered.read_tag().unwrap(), "ozz-animation");
            assert_eq!(buffered.read_version().unwrap(), 7);
        }

        // Huge untrusted count on a tiny stream should hit EOF without huge upfront allocation.
        let mut tiny = Archive::from_vec(vec![1u8]).unwrap();
        assert!(tiny.read_vec::<u32>(usize::MAX / 4).unwrap_err().is_io());

        // Endian tag must be 0 (big) or 1 (little).
        assert!(matches!(Archive::from_vec(vec![2u8]), Err(OzzError::InvalidTag)));
    }
}
