//! The on-disk shard format.
//!
//! ```text
//! "CDST"                  magic
//! version: u16            = 1
//! temperature_cp: f32     teacher temperature
//! mate_cp: f32            centipawn value of a mate
//! then, per record:
//!   tag: u8               1 = record follows, 0 = end of shard
//!   fen_len: u16
//!   fen: bytes
//!   move_count: u16
//!   move_count × { move: u16, cp: i16, mate: i16 }
//! ```
//!
//! All integers are little-endian. A score is `cp` when `mate` is zero and a
//! mate distance otherwise. The end tag makes a shard that was cut short
//! (killed generator, full disk) fail on read instead of passing a truncated
//! file off as complete.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

use crate::board::MoveIndex;
use crate::teacher::{Score, TeacherParams};

/// File signature.
pub const MAGIC: [u8; 4] = *b"CDST";
/// Format version.
pub const VERSION: u16 = 1;
/// Extension and suffix used to find shards in a directory.
pub const EXTENSION: &str = "cdst";

const TAG_RECORD: u8 = 1;
const TAG_END: u8 = 0;
const SCORE_BYTES: usize = 6;

/// The teacher settings a shard was generated with.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShardHeader {
    /// See [`TeacherParams::temperature_cp`].
    pub temperature_cp: f32,
    /// See [`TeacherParams::mate_cp`].
    pub mate_cp: f32,
}

impl From<TeacherParams> for ShardHeader {
    fn from(params: TeacherParams) -> Self {
        Self {
            temperature_cp: params.temperature_cp as f32,
            mate_cp: params.mate_cp as f32,
        }
    }
}

impl From<ShardHeader> for TeacherParams {
    fn from(header: ShardHeader) -> Self {
        Self {
            temperature_cp: f64::from(header.temperature_cp),
            mate_cp: f64::from(header.mate_cp),
        }
    }
}

/// One position and the teacher's ranking of its moves.
#[derive(Debug, Clone, PartialEq)]
pub struct ShardRecord {
    /// The position, as FEN.
    pub fen: String,
    /// The scored moves, best first, with their policy indices.
    pub moves: Vec<(MoveIndex, Score)>,
}

/// Writes one shard.
#[derive(Debug)]
pub struct ShardWriter {
    path: PathBuf,
    out: BufWriter<File>,
    written: usize,
}

impl ShardWriter {
    /// Creates the shard file and writes its header.
    pub fn create(path: &Path, header: ShardHeader) -> Result<Self> {
        let file =
            File::create(path).with_context(|| format!("creating shard `{}`", path.display()))?;
        let mut out = BufWriter::new(file);
        out.write_all(&MAGIC)?;
        out.write_all(&VERSION.to_le_bytes())?;
        out.write_all(&header.temperature_cp.to_le_bytes())?;
        out.write_all(&header.mate_cp.to_le_bytes())?;
        Ok(Self {
            path: path.to_path_buf(),
            out,
            written: 0,
        })
    }

    /// Number of records written so far.
    pub fn written(&self) -> usize {
        self.written
    }

    /// Appends one record.
    pub fn push(&mut self, record: &ShardRecord) -> Result<()> {
        if record.moves.is_empty() {
            bail!("record `{}` has no scored moves", record.fen);
        }
        if record.fen.len() > usize::from(u16::MAX) {
            bail!("FEN is longer than {} bytes", u16::MAX);
        }
        let move_count: u16 = record
            .moves
            .len()
            .try_into()
            .context("more scored moves than a shard record can hold")?;

        self.out.write_all(&[TAG_RECORD])?;
        self.out
            .write_all(&(record.fen.len() as u16).to_le_bytes())?;
        self.out.write_all(record.fen.as_bytes())?;
        self.out.write_all(&move_count.to_le_bytes())?;
        for (index, score) in &record.moves {
            self.out.write_all(&index.to_le_bytes())?;
            let (cp, mate) = match *score {
                Score::Cp(cp) => (cp, 0),
                Score::Mate(mate) => (0, mate),
            };
            let cp: i16 = cp
                .try_into()
                .with_context(|| format!("centipawn score {cp} does not fit i16"))?;
            let mate: i16 = mate
                .try_into()
                .with_context(|| format!("mate score {mate} does not fit i16"))?;
            self.out.write_all(&cp.to_le_bytes())?;
            self.out.write_all(&mate.to_le_bytes())?;
        }
        self.written += 1;
        Ok(())
    }

    /// Writes the end tag and flushes.
    pub fn finish(mut self) -> Result<()> {
        self.out.write_all(&[TAG_END])?;
        self.out
            .flush()
            .with_context(|| format!("writing shard `{}`", self.path.display()))
    }
}

/// Reads one shard record at a time.
#[derive(Debug)]
pub struct ShardReader {
    path: PathBuf,
    input: BufReader<File>,
    header: ShardHeader,
    done: bool,
}

impl ShardReader {
    /// Opens a shard and validates its magic and version.
    pub fn open(path: &Path) -> Result<Self> {
        let file =
            File::open(path).with_context(|| format!("opening shard `{}`", path.display()))?;
        let mut input = BufReader::new(file);
        let mut magic = [0u8; 4];
        input.read_exact(&mut magic)?;
        if magic != MAGIC {
            bail!("`{}` is not a chess-distill shard", path.display());
        }
        let version = read_u16(&mut input)?;
        if version != VERSION {
            bail!(
                "`{}` has shard version {version}, this build reads version {VERSION}",
                path.display()
            );
        }
        let temperature_cp = f32::from_bits(read_u32(&mut input)?);
        let mate_cp = f32::from_bits(read_u32(&mut input)?);
        Ok(Self {
            path: path.to_path_buf(),
            input,
            header: ShardHeader {
                temperature_cp,
                mate_cp,
            },
            done: false,
        })
    }

    /// The teacher settings recorded in the header.
    pub fn header(&self) -> ShardHeader {
        self.header
    }

    /// The next record, or `None` once the end tag has been read.
    pub fn next_record(&mut self) -> Result<Option<ShardRecord>> {
        if self.done {
            return Ok(None);
        }
        let mut tag = [0u8; 1];
        self.input
            .read_exact(&mut tag)
            .with_context(|| format!("`{}` ended without an end tag", self.path.display()))?;
        match tag[0] {
            TAG_END => {
                self.done = true;
                Ok(None)
            }
            TAG_RECORD => Ok(Some(self.read_record()?)),
            other => bail!("`{}` has unknown record tag {other}", self.path.display()),
        }
    }

    fn read_record(&mut self) -> Result<ShardRecord> {
        let fen_len = usize::from(read_u16(&mut self.input)?);
        let mut fen = vec![0u8; fen_len];
        self.input.read_exact(&mut fen)?;
        let fen = String::from_utf8(fen).context("FEN is not UTF-8")?;

        let move_count = usize::from(read_u16(&mut self.input)?);
        let mut moves = Vec::with_capacity(move_count);
        let mut buf = [0u8; SCORE_BYTES];
        for _ in 0..move_count {
            self.input.read_exact(&mut buf)?;
            let index = MoveIndex::from_le_bytes([buf[0], buf[1]]);
            let cp = i16::from_le_bytes([buf[2], buf[3]]);
            let mate = i16::from_le_bytes([buf[4], buf[5]]);
            let score = if mate == 0 {
                Score::Cp(i32::from(cp))
            } else {
                Score::Mate(i32::from(mate))
            };
            moves.push((index, score));
        }
        Ok(ShardRecord { fen, moves })
    }
}

fn read_u16(input: &mut impl BufRead) -> Result<u16> {
    let mut buf = [0u8; 2];
    input.read_exact(&mut buf)?;
    Ok(u16::from_le_bytes(buf))
}

fn read_u32(input: &mut impl BufRead) -> Result<u32> {
    let mut buf = [0u8; 4];
    input.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_path(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("chess-distill-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    fn records() -> Vec<ShardRecord> {
        vec![
            ShardRecord {
                fen: "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".to_string(),
                moves: vec![
                    (
                        crate::board::mv::index(
                            crate::board::position::legal_moves(&crate::board::position::startpos())
                                [0],
                        ),
                        Score::Cp(31),
                    ),
                    (1234, Score::Mate(-4)),
                ],
            },
            ShardRecord {
                fen: "4k3/8/8/8/8/8/8/4K3 w - - 0 1".to_string(),
                moves: vec![(20479, Score::Cp(-32000))],
            },
        ]
    }

    #[test]
    fn writes_and_reads_records() {
        let path = temp_path("roundtrip.cdst");
        let header = ShardHeader {
            temperature_cp: 120.0,
            mate_cp: 9_000.0,
        };
        let mut writer = ShardWriter::create(&path, header).unwrap();
        for record in records() {
            writer.push(&record).unwrap();
        }
        assert_eq!(writer.written(), 2);
        writer.finish().unwrap();

        let mut reader = ShardReader::open(&path).unwrap();
        assert_eq!(reader.header(), header);
        let mut read = Vec::new();
        while let Some(record) = reader.next_record().unwrap() {
            read.push(record);
        }
        assert_eq!(read, records());
        assert_eq!(reader.next_record().unwrap(), None);
    }

    #[test]
    fn rejects_a_shard_without_an_end_tag() {
        let path = temp_path("truncated.cdst");
        let mut writer = ShardWriter::create(
            &path,
            ShardHeader {
                temperature_cp: 100.0,
                mate_cp: 10_000.0,
            },
        )
        .unwrap();
        writer.push(&records()[0]).unwrap();
        writer.out.flush().unwrap();
        // Dropping without `finish` leaves the shard unterminated.
        drop(writer);

        let mut reader = ShardReader::open(&path).unwrap();
        assert!(reader.next_record().unwrap().is_some());
        assert!(reader.next_record().is_err());
    }

    #[test]
    fn rejects_foreign_files_and_bad_versions() {
        let path = temp_path("foreign.cdst");
        std::fs::write(&path, b"not a shard at all").unwrap();
        assert!(ShardReader::open(&path).is_err());

        let path = temp_path("version.cdst");
        let mut bytes = Vec::from(*b"CDST");
        bytes.extend_from_slice(&(VERSION + 1).to_le_bytes());
        bytes.extend_from_slice(&100f32.to_le_bytes());
        bytes.extend_from_slice(&10_000f32.to_le_bytes());
        std::fs::write(&path, bytes).unwrap();
        assert!(ShardReader::open(&path).is_err());
    }
}
