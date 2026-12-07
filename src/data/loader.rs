//! Batches out of the shard directory.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};
use candle_core::Device;

use crate::teacher::TeacherParams;

use super::sample::{Batch, Sample, collate};
use super::shard::{EXTENSION, ShardReader};

/// Reads shards in file-name order and hands out batches.
#[derive(Debug)]
pub struct Batcher {
    shards: Vec<PathBuf>,
    next_shard: usize,
    reader: Option<ShardReader>,
    skipped: usize,
}

impl Batcher {
    /// Lists the shards in `dir`. A directory without a shard is an error: a
    /// training run that silently trains on nothing is worse than a failure.
    pub fn new(dir: &Path) -> Result<Self> {
        let mut shards = Vec::new();
        for entry in std::fs::read_dir(dir)
            .with_context(|| format!("reading data directory `{}`", dir.display()))?
        {
            let path = entry?.path();
            if path.extension().is_some_and(|ext| ext == EXTENSION) {
                shards.push(path);
            }
        }
        shards.sort();
        if shards.is_empty() {
            bail!("no `.{EXTENSION}` shards in `{}`", dir.display());
        }
        Ok(Self {
            shards,
            next_shard: 0,
            reader: None,
            skipped: 0,
        })
    }

    /// Records skipped because the position has no legal move.
    pub fn skipped(&self) -> usize {
        self.skipped
    }

    /// Starts again at the first shard.
    pub fn rewind(&mut self) {
        self.next_shard = 0;
        self.reader = None;
    }

    /// The next full batch, or `None` once every shard has been read.
    ///
    /// A batch is short only at the end of the data.
    pub fn next_batch(&mut self, size: usize, device: &Device) -> Result<Option<Batch>> {
        if size == 0 {
            bail!("batch size must be positive");
        }
        let mut samples: Vec<Sample> = Vec::with_capacity(size);
        while samples.len() < size {
            if self.reader.is_none() {
                if self.next_shard == self.shards.len() {
                    break;
                }
                let path = &self.shards[self.next_shard];
                self.reader = Some(ShardReader::open(path)?);
                self.next_shard += 1;
            }
            let reader = self.reader.as_mut().expect("reader was just opened");
            let params: TeacherParams = reader.header().into();
            match reader.next_record()? {
                Some(record) => match Sample::from_record(&record, &params)? {
                    Some(sample) => samples.push(sample),
                    None => self.skipped += 1,
                },
                None => self.reader = None,
            }
        }
        if samples.is_empty() {
            return Ok(None);
        }
        Ok(Some(collate(&samples, device)?))
    }
}
