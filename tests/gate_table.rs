//! The gate is the record's central deliverable: one table, every measured
//! comparison, and a verdict that follows from the written rule. These tests
//! read `docs/runs/gates.md` and hold it to that, so a row cannot drift from the
//! rule it claims to apply and the tables cannot disagree with each other.

use std::collections::HashMap;
use std::path::Path;

/// One row of the gate table.
#[derive(Debug)]
struct Row {
    line: usize,
    arm: String,
    kl: f64,
    top1: f64,
    overlap: f64,
    reference: Option<String>,
    delta_kl: Option<f64>,
    times_spread: Option<f64>,
    delta_top1: Option<f64>,
    delta_overlap: Option<f64>,
    verdict: String,
}

fn record(path: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(path);
    std::fs::read_to_string(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()))
}

/// A cell as a number: the table prints negation with U+2212 and differences
/// with an explicit sign, so both are normalised here.
fn number(cell: &str) -> Option<f64> {
    let cleaned = cell.trim().replace('\u{2212}', "-");
    let cleaned = cleaned.trim_end_matches('×').trim();
    let cleaned = cleaned.strip_prefix('+').unwrap_or(cleaned);
    cleaned.parse().ok()
}

fn rows(text: &str) -> Vec<Row> {
    let mut rows = Vec::new();
    // The gate table is the one under its own header; the outcome legend above it
    // and any table below it are not read.
    let mut started = false;
    for (index, line) in text.lines().enumerate() {
        let trimmed = line.trim_start();
        if !started {
            if trimmed.starts_with("| arm | KL | top-1 |") {
                started = true;
            }
            continue;
        }
        let Some(rest) = trimmed.strip_prefix("| `") else {
            continue;
        };
        let cells: Vec<&str> = line
            .trim()
            .trim_start_matches('|')
            .trim_end_matches('|')
            .split('|')
            .map(str::trim)
            .collect();
        assert_eq!(
            cells.len(),
            10,
            "line {}: {} cells, the table has ten",
            index + 1,
            cells.len()
        );
        let arm = rest.split('`').next().unwrap_or_default().to_string();
        let reference = cells[4].trim_matches('`');
        rows.push(Row {
            line: index + 1,
            arm,
            kl: number(cells[1]).unwrap_or_else(|| panic!("line {}: KL", index + 1)),
            top1: number(cells[2]).unwrap_or_else(|| panic!("line {}: top-1", index + 1)),
            overlap: number(cells[3]).unwrap_or_else(|| panic!("line {}: overlap", index + 1)),
            reference: if reference == "—" {
                None
            } else {
                Some(reference.to_string())
            },
            delta_kl: number(cells[5]),
            times_spread: number(cells[6]),
            delta_top1: number(cells[7]),
            delta_overlap: number(cells[8]),
            verdict: cells[9].to_string(),
        });
    }
    assert!(started, "the gate table has no header");
    assert!(rows.len() > 10, "the gate table holds {} rows", rows.len());
    rows
}

fn gate() -> (String, Vec<Row>) {
    let text = record("docs/runs/gates.md");
    let rows = rows(&text);
    (text, rows)
}

/// `run,corpus,samples,epochs,kl,overlap,top1,value`, one row per measured line.
fn ladder() -> HashMap<String, (f64, f64, f64, f64)> {
    let text = record("docs/runs/ladder.csv");
    let mut map = HashMap::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("run,") {
            continue;
        }
        let cells: Vec<&str> = line.split(',').map(str::trim).collect();
        if cells.len() < 8 {
            continue;
        }
        let (Ok(samples), Ok(kl), Ok(overlap), Ok(top1)) = (
            cells[2].parse::<f64>(),
            cells[4].parse::<f64>(),
            cells[5].parse::<f64>(),
            cells[6].parse::<f64>(),
        ) else {
            continue;
        };
        map.insert(cells[0].to_string(), (samples, kl, overlap, top1));
    }
    map
}

/// The spread the gate uses at a budget, from its own table.
fn spread(samples: f64) -> f64 {
    // 0.0195 is the 48,000-sample screen tolerance; every arm past that budget is
    // judged against the 792,000-position spread of 0.0389, the larger number,
    // including the lookahead arm that ran 768,000 samples on the 792k corpus.
    if samples <= 48_000.0 { 0.0195 } else { 0.0389 }
}

/// The outcome the rule gives: a fall past the spread with both other columns
/// flat or up is a result, a fall past it with either falling is bought by
/// hedging, a rise past it is not a result, and anything else is inside.
fn expected(delta_kl: f64, delta_top1: f64, delta_overlap: f64, spread: f64) -> &'static str {
    if delta_kl.abs() <= spread {
        "inside the spread"
    } else if delta_kl > 0.0 {
        "not a result"
    } else if delta_top1 < 0.0 || delta_overlap < 0.0 {
        "bought by hedging"
    } else {
        "result"
    }
}

/// The outcome a verdict cell names, or `None` for a reference row. The goal
/// names the hedging outcome in full and the legend names its class, so the
/// comparison is on the class.
fn verdict_outcome(cell: &str) -> Option<&str> {
    let rest = cell.strip_prefix("**gate: ")?;
    let named = rest.split("**").next().unwrap_or(rest).trim();
    Some(named.strip_suffix(", not a result").unwrap_or(named))
}

#[test]
fn the_gate_table_is_one_unbroken_table() {
    let (_, rows) = gate();
    for pair in rows.windows(2) {
        assert_eq!(
            pair[1].line,
            pair[0].line + 1,
            "the table breaks between line {} and line {}; a blank line or a \
             paragraph inside it renders the rest as prose",
            pair[0].line,
            pair[1].line
        );
    }
    let references = rows.iter().filter(|row| row.reference.is_none()).count();
    assert!(references >= 1, "the table needs measured references");
    for row in &rows {
        let reference = row.reference.is_some();
        let verdict = verdict_outcome(&row.verdict).is_some();
        assert_eq!(
            reference, verdict,
            "line {}: a reference row carries no verdict and a verdict row carries a reference",
            row.line
        );
    }
}

#[test]
fn every_verdict_follows_from_the_rule() {
    let (_, rows) = gate();
    let ladder = ladder();
    let measured: HashMap<&str, f64> = rows.iter().map(|row| (row.arm.as_str(), row.kl)).collect();
    for row in &rows {
        let Some(reference) = &row.reference else {
            continue;
        };
        // Every reference a verdict uses is a row of this table, not a value read
        // from elsewhere: the table must carry the numbers it computes against.
        let baseline = measured
            .get(reference.as_str())
            .copied()
            .unwrap_or_else(|| {
                panic!(
                    "line {}: reference `{reference}` has no row of its own in the table",
                    row.line
                )
            });
        let (samples, _, _, _) = *ladder
            .get(&row.arm)
            .unwrap_or_else(|| panic!("line {}: `{}` is not in ladder.csv", row.line, row.arm));
        let spread = spread(samples);

        let delta_kl = row.kl - baseline;
        let printed = row.delta_kl.expect("a verdict row prints its difference");
        assert!(
            (delta_kl - printed).abs() < 2e-3,
            "line {}: KL {} against {} is {delta_kl:+.4}, the table prints {printed:+.4}",
            row.line,
            row.arm,
            reference
        );
        let times = row.times_spread.expect("a verdict row prints its multiple");
        assert!(
            (delta_kl.abs() / spread - times).abs() <= 0.5,
            "line {}: |{delta_kl:+.4}| / {spread} is {:.2}, the table prints {times}",
            row.line,
            delta_kl.abs() / spread
        );

        let outcome = expected(
            delta_kl,
            row.delta_top1
                .expect("a verdict row prints its top-1 change"),
            row.delta_overlap
                .expect("a verdict row prints its overlap change"),
            spread,
        );
        let printed_outcome = verdict_outcome(&row.verdict)
            .unwrap_or_else(|| panic!("line {}: no verdict", row.line));
        assert_eq!(
            printed_outcome,
            outcome,
            "line {}: `{}` against `{reference}` is {delta_kl:+.4} ({} spreads) and the \
             rule makes it `{outcome}`, the table says `{printed_outcome}`",
            row.line,
            row.arm,
            (delta_kl / spread).round()
        );
    }
}

#[test]
fn the_tables_agree_with_each_other_and_with_the_records() {
    let (_, rows) = gate();
    let ladder = ladder();
    for row in &rows {
        let (_, kl, overlap, top1) = *ladder
            .get(&row.arm)
            .unwrap_or_else(|| panic!("`{}` has a verdict but no row in ladder.csv", row.arm));
        assert!(
            (kl - row.kl).abs() < 1e-3,
            "`{}`: ladder.csv says {kl}, the gate table {}",
            row.arm,
            row.kl
        );
        assert!(
            (overlap - row.overlap).abs() < 1e-3,
            "`{}`: ladder.csv says overlap {overlap}, the gate table {}",
            row.arm,
            row.overlap
        );
        assert!(
            (top1 - row.top1).abs() < 1e-3,
            "`{}`: ladder.csv says top-1 {top1}, the gate table {}",
            row.arm,
            row.top1
        );
        let eval = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("docs/runs")
            .join(&row.arm)
            .join("eval.txt");
        let Ok(text) = std::fs::read_to_string(&eval) else {
            continue;
        };
        // An eval.txt may list more than one save; the recorded number is the
        // final one, and a single-save record is the fallback.
        let line = text
            .lines()
            .find(|line| line.contains(" final "))
            .or_else(|| text.lines().next())
            .unwrap_or_default();
        let scored: f64 = line
            .split(" kl ")
            .nth(1)
            .and_then(|rest| rest.split_whitespace().next())
            .and_then(|value| value.parse().ok())
            .unwrap_or_else(|| panic!("{}: no holdout kl on the final line", eval.display()));
        assert!(
            (scored - row.kl).abs() < 1e-3,
            "`{}`: eval.txt says {scored}, the gate table {}",
            row.arm,
            row.kl
        );
    }
}

/// The three differences a verdict prints are the row's own columns minus the
/// reference row's, so a stale baseline cannot sit in the table unnoticed.
#[test]
fn the_printed_differences_follow_from_the_two_rows() {
    let (_, rows) = gate();
    let printed: HashMap<&str, &Row> = rows.iter().map(|row| (row.arm.as_str(), row)).collect();
    for row in &rows {
        let Some(reference) = &row.reference else {
            continue;
        };
        let baseline = printed
            .get(reference.as_str())
            .unwrap_or_else(|| panic!("line {}: `{reference}` has no row", row.line));
        let pairs: [(f64, f64, f64, &str); 3] = [
            (
                row.kl - baseline.kl,
                row.delta_kl.expect("a verdict row prints ΔKL"),
                5e-4,
                "KL",
            ),
            (
                row.top1 - baseline.top1,
                row.delta_top1.expect("a verdict row prints Δtop-1"),
                5e-4,
                "top-1",
            ),
            (
                row.overlap - baseline.overlap,
                row.delta_overlap.expect("a verdict row prints Δoverlap"),
                5e-4,
                "overlap",
            ),
        ];
        for (computed, claimed, tolerance, what) in pairs {
            assert!(
                (computed - claimed).abs() < tolerance,
                "line {}: `{}` against `{reference}` prints Δ{what} {claimed:+.4}, the two rows \
                 give {computed:+.4}",
                row.line,
                row.arm
            );
        }
    }
}
