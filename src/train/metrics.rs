//! The loss history of a run, on disk.
//!
//! Every step appends one row to `<run>/metrics.csv`, flushed immediately: a
//! run that is stopped, killed or interrupted keeps the curve up to its last
//! completed step, and `chess-distill plot` redraws it from the file alone.

use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail};

/// File name inside the run directory.
pub const FILE: &str = "metrics.csv";

const HEADER: &str = "step,loss,top1,lr";

/// One row of the history.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetricPoint {
    /// Optimizer step, counting from 1.
    pub step: usize,
    /// Cross entropy against the teacher, mean over the batch.
    pub loss: f32,
    /// Fraction of positions whose best legal move is the teacher's.
    pub top1: f32,
    /// Learning rate used by the step.
    pub lr: f64,
}

/// Appends rows to the run's CSV.
#[derive(Debug)]
pub struct MetricsWriter {
    path: PathBuf,
    out: BufWriter<File>,
}

impl MetricsWriter {
    /// Creates `dir/metrics.csv`, replacing an earlier file.
    pub fn create(dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(dir)
            .with_context(|| format!("creating run directory `{}`", dir.display()))?;
        let path = dir.join(FILE);
        let file = File::create(&path)
            .with_context(|| format!("creating metrics file `{}`", path.display()))?;
        let mut out = BufWriter::new(file);
        writeln!(out, "{HEADER}")?;
        out.flush()?;
        Ok(Self { path, out })
    }

    /// The file being written.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Writes one row and flushes it.
    pub fn record(&mut self, point: MetricPoint) -> Result<()> {
        writeln!(
            self.out,
            "{},{},{},{}",
            point.step, point.loss, point.top1, point.lr
        )
        .with_context(|| format!("appending to `{}`", self.path.display()))?;
        self.out.flush()?;
        Ok(())
    }
}

/// Reads a run's history.
///
/// A run killed mid-write leaves a partial last line; that line is dropped. A
/// malformed line anywhere else is an error: the file is machine-written, so a
/// bad row means the file was edited or mixed up, not that the run was cut
/// short.
pub fn read(dir: &Path) -> Result<Vec<MetricPoint>> {
    let path = dir.join(FILE);
    let file =
        File::open(&path).with_context(|| format!("opening metrics file `{}`", path.display()))?;
    let mut points = Vec::new();
    let mut lines = BufReader::new(file).lines().enumerate();
    lines.next(); // header
    let mut pending: Option<String> = None;
    for (index, line) in lines {
        let line = line?;
        if let Some(previous) = pending.replace(line.clone()) {
            points.push(parse_line(&path, index, &previous)?);
        }
    }
    // The last line is parsed leniently: a killed run leaves it incomplete.
    if let Some(last) = pending
        && let Ok(point) = parse_line(&path, usize::MAX, &last)
    {
        points.push(point);
    }
    if points.is_empty() {
        bail!("`{}` holds no complete row", path.display());
    }
    Ok(points)
}

fn parse_line(path: &Path, index: usize, line: &str) -> Result<MetricPoint> {
    let fields: Vec<&str> = line.split(',').collect();
    let [step, loss, top1, lr] = fields.as_slice() else {
        bail!(
            "`{}` line {index} has {} fields, expected 4",
            path.display(),
            fields.len()
        );
    };
    let number = |field: &str, what: &str| -> Result<f64> {
        field
            .trim()
            .parse::<f64>()
            .with_context(|| format!("`{}` line {index}: {what} `{field}`", path.display()))
    };
    Ok(MetricPoint {
        step: number(step, "step")? as usize,
        loss: number(loss, "loss")? as f32,
        top1: number(top1, "top1")? as f32,
        lr: number(lr, "learning rate")?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "chess-distill-metrics-{}-{name}",
            std::process::id()
        ));
        std::fs::remove_dir_all(&dir).ok();
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn roundtrips_a_history() {
        let dir = run_dir("roundtrip");
        let mut writer = MetricsWriter::create(&dir).unwrap();
        let expected = [
            MetricPoint {
                step: 1,
                loss: 9.0,
                top1: 0.0,
                lr: 1e-6,
            },
            MetricPoint {
                step: 2,
                loss: 3.5,
                top1: 0.25,
                lr: 2e-6,
            },
        ];
        for point in expected {
            writer.record(point).unwrap();
        }
        let read_back = read(&dir).unwrap();
        assert_eq!(read_back.len(), 2);
        assert_eq!(read_back[0], expected[0]);
        assert_eq!(read_back[1], expected[1]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn drops_a_partial_last_row() {
        let dir = run_dir("partial");
        let mut writer = MetricsWriter::create(&dir).unwrap();
        writer
            .record(MetricPoint {
                step: 1,
                loss: 4.0,
                top1: 0.5,
                lr: 1e-3,
            })
            .unwrap();
        let path = dir.join(FILE);
        let mut text = std::fs::read_to_string(&path).unwrap();
        text.push_str("2,3.1");
        std::fs::write(&path, text).unwrap();
        assert_eq!(read(&dir).unwrap().len(), 1);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_broken_earlier_row_is_an_error() {
        let dir = run_dir("broken");
        let path = dir.join(FILE);
        std::fs::write(&path, "step,loss,top1,lr\n1,oops,0,1\n2,3,0,1\n").unwrap();
        assert!(read(&dir).is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
