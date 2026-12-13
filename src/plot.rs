//! Loss curves as an SVG.
//!
//! The figure is drawn from `metrics.csv` alone, so any run — finished,
//! interrupted, or produced on another machine — can be plotted later with
//! `chess-distill plot --run <dir>`. Several runs on one figure is the
//! comparison case; one run also shows its per-step loss.

use std::fmt::Write as _;

use crate::train::metrics::MetricPoint;

const WIDTH: f64 = 960.0;
const HEIGHT: f64 = 540.0;
const LEFT: f64 = 78.0;
const RIGHT: f64 = 28.0;
const TOP: f64 = 56.0;
const BOTTOM: f64 = 62.0;
const MAX_POINTS: usize = 1_500;
const Y_TICKS: usize = 5;
const X_TICKS: usize = 6;
/// Window of the running mean drawn over the per-step loss: one batch's loss is
/// noisy, and the trend is what the reader needs.
const SMOOTH_WINDOW: usize = 19;
/// Colour per series, in order.
const COLORS: [&str; 8] = [
    "#1f6feb", "#d1495b", "#2a9d8f", "#8a4fbd", "#e08a1e", "#4a4a4a", "#b0207a", "#6b8e23",
];

/// One run's history as it appears in the figure.
#[derive(Debug, Clone, Copy)]
pub struct Series<'a> {
    /// Legend text.
    pub name: &'a str,
    /// The run's rows.
    pub points: &'a [MetricPoint],
}

/// Renders the history of one or more runs as a standalone SVG document.
pub fn loss_svg(series: &[Series<'_>], title: &str) -> String {
    let series: Vec<Series<'_>> = series
        .iter()
        .copied()
        .filter(|series| !series.points.is_empty())
        .collect();
    assert!(!series.is_empty(), "a figure needs at least one point");
    assert!(
        series.len() <= COLORS.len(),
        "too many series for the palette"
    );

    let (x0, x1) = (LEFT, WIDTH - RIGHT);
    let (y0, y1) = (TOP, HEIGHT - BOTTOM);

    let step_lo = series
        .iter()
        .flat_map(|s| s.points.iter().map(|p| p.step))
        .min()
        .unwrap();
    let step_hi = series
        .iter()
        .flat_map(|s| s.points.iter().map(|p| p.step))
        .max()
        .unwrap();
    let (step_lo, step_hi) = if step_hi > step_lo {
        (step_lo as f64, step_hi as f64)
    } else {
        (step_lo as f64 - 1.0, step_hi as f64 + 1.0)
    };

    let mut loss_lo = f64::INFINITY;
    let mut loss_hi = f64::NEG_INFINITY;
    for point in series.iter().flat_map(|s| s.points.iter()) {
        loss_lo = loss_lo.min(point.loss as f64);
        loss_hi = loss_hi.max(point.loss as f64);
        if point.entropy.is_finite() {
            loss_lo = loss_lo.min(point.kl as f64);
            loss_hi = loss_hi.max(point.kl as f64);
        }
    }
    let pad = ((loss_hi - loss_lo) * 0.06).max(1e-3);
    let (loss_lo, loss_hi) = (loss_lo - pad, loss_hi + pad);

    let px = |step: f64| x0 + (step - step_lo) / (step_hi - step_lo) * (x1 - x0);
    let py = |loss: f64| y1 - (loss - loss_lo) / (loss_hi - loss_lo) * (y1 - y0);

    let mut svg = String::new();
    let _ = write!(
        svg,
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">
<style>
.axis{{stroke:#444;stroke-width:1}}
.grid{{stroke:#d8d8d8;stroke-width:1;stroke-dasharray:3 3}}
.tick{{fill:#333;font-family:sans-serif;font-size:12px}}
.label{{fill:#222;font-family:sans-serif;font-size:13px}}
.title{{fill:#111;font-family:sans-serif;font-size:17px;font-weight:600}}
.raw{{fill:none;stroke:#a8c7fa;stroke-width:1}}
.mean{{fill:none;stroke-width:2}}
.kl{{fill:none;stroke-width:1.2;stroke-dasharray:5 3}}
</style>
<rect width="100%" height="100%" fill="#ffffff"/>
<text class="title" x="{cx}" y="28" text-anchor="middle">{title}</text>
"##,
        cx = WIDTH / 2.0,
        title = escape(title),
    );

    for tick in 0..=Y_TICKS {
        let fraction = tick as f64 / Y_TICKS as f64;
        let value = loss_lo + (loss_hi - loss_lo) * fraction;
        let y = py(value);
        let _ = write!(
            svg,
            r##"<line class="grid" x1="{x0}" y1="{y:.1}" x2="{x1}" y2="{y:.1}"/>
<text class="tick" x="{tx}" y="{ty:.1}" text-anchor="end">{value:.3}</text>
"##,
            x0 = x0,
            x1 = x1,
            tx = x0 - 8.0,
            ty = y + 4.0,
            value = value,
        );
    }

    let step_span = step_hi - step_lo;
    for tick in 0..=X_TICKS {
        let fraction = tick as f64 / X_TICKS as f64;
        let value = step_lo + step_span * fraction;
        let x = px(value);
        let _ = write!(
            svg,
            r##"<line class="grid" x1="{x:.1}" y1="{y0}" x2="{x:.1}" y2="{y1}"/>
<text class="tick" x="{x:.1}" y="{ty:.1}" text-anchor="middle">{label}</text>
"##,
            y0 = y0,
            y1 = y1,
            ty = y1 + 20.0,
            label = value.round() as i64,
        );
    }

    let show_raw = series.len() == 1;
    let mut any_kl = false;
    for (index, series) in series.iter().enumerate() {
        let color = COLORS[index];
        let losses: Vec<f64> = series.points.iter().map(|p| p.loss as f64).collect();
        let mean = exponential_mean(&losses, SMOOTH_WINDOW);
        let stride = series.points.len().div_ceil(MAX_POINTS).max(1);

        let mut sampled: Vec<usize> = (0..series.points.len()).step_by(stride).collect();
        if sampled.last() != Some(&(series.points.len() - 1)) {
            sampled.push(series.points.len() - 1);
        }

        let mut raw = String::new();
        let mut smoothed = String::new();
        for (position, point) in sampled.iter().enumerate() {
            let prefix = if position == 0 { "" } else { " " };
            let x = px(series.points[*point].step as f64);
            let _ = write!(raw, "{prefix}{x:.1},{:.1}", py(losses[*point]));
            let _ = write!(smoothed, "{prefix}{x:.1},{:.1}", py(mean[*point]));
        }
        if show_raw {
            let _ = writeln!(svg, "<polyline class=\"raw\" points=\"{raw}\"/>");
        }
        let _ = writeln!(
            svg,
            "<polyline class=\"mean\" stroke=\"{color}\" points=\"{smoothed}\"/>"
        );

        // A run recorded before the decomposition has no entropy column; it
        // gets no KL curve rather than a curve of NaNs. The KL is drawn as its
        // running mean for the same reason the loss is: one batch is noise.
        if series.points.iter().all(|point| point.entropy.is_finite()) {
            let kls: Vec<f64> = series.points.iter().map(|point| point.kl as f64).collect();
            let kl_mean = exponential_mean(&kls, SMOOTH_WINDOW);
            let mut dashed = String::new();
            for (position, point) in sampled.iter().enumerate() {
                let prefix = if position == 0 { "" } else { " " };
                let x = px(series.points[*point].step as f64);
                let _ = write!(dashed, "{prefix}{x:.1},{:.1}", py(kl_mean[*point]));
            }
            let _ = writeln!(
                svg,
                "<polyline class=\"kl\" stroke=\"{color}\" points=\"{dashed}\"/>"
            );
            any_kl = true;
        }

        let row = index as f64;
        let legend_y = y0 + 16.0 + row * 18.0;
        let _ = write!(
            svg,
            r##"<line x1="{swatch_x}" y1="{legend_y}" x2="{swatch_end}" y2="{legend_y}" stroke="{color}" stroke-width="2"/>
<text class="tick" x="{legend_text}" y="{legend_text_y}">{name}</text>
"##,
            swatch_x = x1 - 226.0,
            swatch_end = x1 - 208.0,
            legend_y = legend_y,
            legend_text = x1 - 200.0,
            legend_text_y = legend_y + 4.0,
            name = escape(series.name),
        );
    }

    if any_kl {
        let legend_y = y0 + 16.0 + series.len() as f64 * 18.0;
        let _ = write!(
            svg,
            r##"<line x1="{swatch_x}" y1="{legend_y}" x2="{swatch_end}" y2="{legend_y}" stroke="#4a4a4a" stroke-width="1.2" stroke-dasharray="5 3"/>
<text class="tick" x="{legend_text}" y="{legend_text_y}">kl, dashed</text>
"##,
            swatch_x = x1 - 226.0,
            swatch_end = x1 - 208.0,
            legend_y = legend_y,
            legend_text = x1 - 200.0,
            legend_text_y = legend_y + 4.0,
        );
    }

    let _ = write!(
        svg,
        r##"<line class="axis" x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}"/>
<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}"/>
<text class="label" x="{xmid:.1}" y="{yaxis:.1}" text-anchor="middle">step</text>
<text class="label" transform="translate(26,{ymid:.1}) rotate(-90)" text-anchor="middle">loss</text>
</svg>
"##,
        x0 = x0,
        x1 = x1,
        y0 = y0,
        y1 = y1,
        xmid = (x0 + x1) / 2.0,
        ymid = (y0 + y1) / 2.0,
        yaxis = HEIGHT - 20.0,
    );
    svg
}

/// Running mean with weight `2 / (window + 1)`, seeded with the first value.
fn exponential_mean(values: &[f64], window: usize) -> Vec<f64> {
    let alpha = 2.0 / (window as f64 + 1.0);
    let mut mean = values[0];
    values
        .iter()
        .map(|value| {
            mean += alpha * (value - mean);
            mean
        })
        .collect()
}

fn escape(text: &str) -> String {
    text.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn points(count: usize) -> Vec<MetricPoint> {
        (1..=count)
            .map(|step| MetricPoint {
                step,
                loss: 8.0 / step as f32,
                top1: 0.0,
                lr: 1e-3,
                entropy: f32::NAN,
                kl: f32::NAN,
                overlap: f32::NAN,
                value: f32::NAN,
            })
            .collect()
    }

    /// The same history with the decomposition filled in.
    fn decomposed(count: usize) -> Vec<MetricPoint> {
        (1..=count)
            .map(|step| MetricPoint::new(step, 8.0 / step as f32, 0.0, 1e-3, 0.5, 0.3, 0.1))
            .collect()
    }

    fn coordinates(svg: &str, class: &str) -> Vec<f64> {
        svg.split(&format!("class=\"{class}\""))
            .nth(1)
            .unwrap()
            .split("points=\"")
            .nth(1)
            .unwrap()
            .split('"')
            .next()
            .unwrap()
            .split(&[' ', ','][..])
            .map(|value| value.parse().unwrap())
            .collect()
    }

    #[test]
    fn one_run_shows_the_step_loss_and_its_mean() {
        let points = points(10);
        let svg = loss_svg(
            &[Series {
                name: "run",
                points: &points,
            }],
            "training loss",
        );
        assert!(svg.starts_with("<svg"));
        assert!(svg.trim_end().ends_with("</svg>"));
        assert_eq!(svg.matches("<polyline").count(), 2);
        assert!(svg.contains(">step<") && svg.contains(">loss<"));

        let raw = coordinates(&svg, "raw");
        assert_eq!(raw.len(), 20);
        assert!(raw.iter().step_by(2).all(|x| (78.0..=932.0).contains(x)));
        assert!(
            raw.iter()
                .skip(1)
                .step_by(2)
                .all(|y| (56.0..=478.0).contains(y))
        );

        // The mean starts at the first loss and lags the falling raw curve.
        let mean = coordinates(&svg, "mean");
        assert_eq!(mean.len(), 20);
        assert_eq!(mean[1], raw[1]);
        assert!(mean.last() < raw.last());
    }

    #[test]
    fn two_runs_draw_only_their_means() {
        let a = points(100);
        let b: Vec<MetricPoint> = points(100)
            .into_iter()
            .map(|mut p| {
                p.loss += 0.5;
                p
            })
            .collect();
        let svg = loss_svg(
            &[
                Series {
                    name: "layernorm",
                    points: &a,
                },
                Series {
                    name: "rmsnorm",
                    points: &b,
                },
            ],
            "training loss",
        );
        assert_eq!(svg.matches("<polyline").count(), 2);
        assert!(!svg.contains("class=\"raw\""));
        assert!(svg.contains(">layernorm<") && svg.contains(">rmsnorm<"));
        assert!(svg.contains(COLORS[0]) && svg.contains(COLORS[1]));
    }

    #[test]
    fn long_histories_are_thinned_but_keep_the_last_point() {
        let points = points(50_000);
        let svg = loss_svg(
            &[Series {
                name: "run",
                points: &points,
            }],
            "training loss",
        );
        let raw = coordinates(&svg, "raw");
        assert!(raw.len() / 2 <= MAX_POINTS + 1, "{} points", raw.len() / 2);
        assert!(raw.len() / 2 > 1_000);
    }

    #[test]
    fn a_decomposed_run_draws_its_kl_beside_the_loss() {
        let points = decomposed(10);
        let svg = loss_svg(
            &[Series {
                name: "run",
                points: &points,
            }],
            "training loss",
        );
        assert_eq!(svg.matches("<polyline").count(), 3);
        assert!(svg.contains("class=\"kl\""));
        assert!(svg.contains(">kl, dashed<"));

        // Both curves are running means, so they keep their order: the KL is
        // the loss minus the 0.5 floor here, and so sits below it everywhere.
        let mean = coordinates(&svg, "mean");
        let kl = coordinates(&svg, "kl");
        assert_eq!(kl.len(), mean.len());
        assert!(
            kl.iter()
                .skip(1)
                .step_by(2)
                .zip(mean.iter().skip(1).step_by(2))
                .all(|(k, l)| k > l),
            "the KL should sit below the loss"
        );
    }

    #[test]
    fn the_scaling_figure_puts_one_marker_per_measured_line() {
        let points = [
            ScalingPoint {
                name: "a",
                corpus: 72_000,
                samples: 768_000.0,
                epochs: 10.7,
                kl: 1.5963,
            },
            ScalingPoint {
                name: "b",
                corpus: 72_000,
                samples: 1_152_000.0,
                epochs: 16.0,
                kl: 1.5675,
            },
            ScalingPoint {
                name: "c",
                corpus: 312_000,
                samples: 768_000.0,
                epochs: 2.5,
                kl: 1.5468,
            },
            ScalingPoint {
                name: "d",
                corpus: 312_000,
                samples: 768_000.0,
                epochs: 2.5,
                kl: 1.5733,
            },
        ];
        let svg = scaling_svg(
            &points,
            "holdout kl against training samples",
            XAxis::Samples,
        );
        assert_eq!(svg.matches("<circle").count(), points.len() + 2);
        // 72k spans two sample budgets and gets a trend; the 312k pair shares
        // one, so joining it would draw a vertical line that reads as a corpus
        // change rather than a measurement.
        assert_eq!(svg.matches("class=\"trend\"").count(), 1);
        assert!(svg.contains("72,000 positions"));
        assert!(svg.contains("holdout kl"));
    }

    #[test]
    fn the_scaling_axis_can_be_epochs() {
        let points = [
            ScalingPoint {
                name: "a",
                corpus: 72_000,
                samples: 768_000.0,
                epochs: 10.7,
                kl: 1.5963,
            },
            ScalingPoint {
                name: "b",
                corpus: 72_000,
                samples: 1_536_000.0,
                epochs: 21.3,
                kl: 1.5899,
            },
        ];
        let svg = scaling_svg(&points, "holdout kl against epochs", XAxis::Epochs);
        assert!(svg.contains(">epochs<"));
        assert!(!svg.contains(">training samples<"));
        // The two runs share a corpus but not an epoch count, so they are joined.
        assert_eq!(svg.matches("class=\"trend\"").count(), 1);
    }

    #[test]
    fn a_claim_figure_draws_a_dot_and_a_reference_per_row() {
        let points = [
            ClaimPoint {
                label: "cheaper",
                value: 1.50,
                reference: 1.55,
            },
            ClaimPoint {
                label: "costlier",
                value: 1.60,
                reference: 1.55,
            },
        ];
        let svg = compare_svg(&points, "claim");
        // One filled marker and one hollow reference per row.
        assert_eq!(svg.matches("<circle").count(), points.len() * 2);
        assert!(svg.contains("-0.0500"));
        assert!(svg.contains("+0.0500"));
        assert!(svg.contains("hollow = reference, filled = measurement"));
        assert!(svg.contains(">cheaper<"));
    }

    #[test]
    fn a_curve_draws_one_line_and_a_marker_per_point() {
        let temperature = [
            CurvePoint { x: 0.5, y: 1.65 },
            CurvePoint { x: 1.0, y: 1.17 },
            CurvePoint { x: 2.0, y: 1.43 },
        ];
        let buckets = [
            CurvePoint { x: 0.17, y: 1.00 },
            CurvePoint { x: 1.35, y: 1.38 },
        ];
        let svg = curve_svg(
            &[
                CurveSeries {
                    name: "tau 1.0",
                    points: &temperature,
                },
                CurveSeries {
                    name: "tau 0.7",
                    points: &buckets,
                },
            ],
            "temperature sweep",
            "tau",
            "holdout kl",
        );
        assert_eq!(svg.matches("class=\"trend\"").count(), 2);
        // One marker per measured point; the legend uses line swatches.
        assert_eq!(
            svg.matches("<circle").count(),
            temperature.len() + buckets.len()
        );
        assert!(svg.contains(">tau<") && svg.contains(">holdout kl<"));
        assert!(svg.contains("tau 1.0") && svg.contains("tau 0.7"));
    }

    #[test]
    fn a_run_without_the_decomposition_has_no_kl_curve() {
        let points = points(10);
        let svg = loss_svg(
            &[Series {
                name: "run",
                points: &points,
            }],
            "training loss",
        );
        assert!(!svg.contains("class=\"kl\""));
        assert!(!svg.contains(">kl, dashed<"));
    }

    #[test]
    fn a_single_point_still_renders() {
        let points = points(1);
        let svg = loss_svg(
            &[Series {
                name: "run",
                points: &points,
            }],
            "training loss",
        );
        assert!(svg.contains("<polyline"));
    }

    #[test]
    fn a_named_run_leaves_the_figure_and_an_unknown_name_is_reported() {
        let names = ["a", "b", "c"];
        let points: Vec<ScalingPoint<'_>> = names
            .iter()
            .enumerate()
            .map(|(index, name)| ScalingPoint {
                name,
                corpus: 72_000,
                samples: 48_000.0,
                epochs: 0.67,
                kl: 1.0 + index as f64,
            })
            .collect();
        let (kept, unmatched) = without_runs(&points, &["b".to_string(), "z".to_string()]);
        assert_eq!(
            kept.iter().map(|point| point.name).collect::<Vec<_>>(),
            ["a", "c"],
            "the named run leaves and the rest keep their order"
        );
        assert_eq!(unmatched, ["z"], "a name that matches no row is reported");
    }

    #[test]
    fn titles_and_names_are_escaped() {
        let points = points(3);
        let svg = loss_svg(
            &[Series {
                name: "a<b",
                points: &points,
            }],
            "run <a> & b",
        );
        assert!(svg.contains("run &lt;a&gt; &amp; b"));
        assert!(svg.contains(">a&lt;b<"));
    }
}

/// One measured holdout line in the scaling figure.
#[derive(Debug, Clone, Copy)]
pub struct ScalingPoint<'a> {
    /// Legend text for the point.
    pub name: &'a str,
    /// Positions in the corpus the run trained on; one colour per corpus.
    pub corpus: usize,
    /// Training samples the run consumed.
    pub samples: f64,
    /// Epochs the run saw, the same samples over its corpus.
    pub epochs: f64,
    /// Holdout KL, the y axis.
    pub kl: f64,
}

/// What the scaling figure puts on its x axis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum XAxis {
    /// Total training samples, the axis experiments are budgeted on.
    Samples,
    /// Epochs, the same samples over the corpus size.
    Epochs,
}

/// Drops the named runs from a figure, returning the points that remain and the
/// names that matched no row.
///
/// The scaling table holds every measured line, including the ablations whose
/// holdout is not a point on a sample curve; a figure that draws the sample
/// curve names the lines it leaves out, so a reader can see what the axis
/// excludes rather than infer it from an axis stretched by one divergent arm.
pub fn without_runs<'a>(
    points: &[ScalingPoint<'a>],
    names: &[String],
) -> (Vec<ScalingPoint<'a>>, Vec<String>) {
    let mut unmatched = Vec::new();
    for name in names {
        if !points.iter().any(|point| point.name == name.as_str()) {
            unmatched.push(name.clone());
        }
    }
    let kept = points
        .iter()
        .filter(|point| !names.iter().any(|name| name.as_str() == point.name))
        .copied()
        .collect();
    (kept, unmatched)
}

/// Renders holdout KL against training samples or epochs, one colour per corpus.
///
/// The figure answers the question the metrics figures cannot: whether a run's
/// holdout moved because it saw more samples or because it saw different ones.
/// Points of one corpus are joined, so a corpus's own sample curve is visible,
/// and the palette keys the corpus sizes in the legend.
pub fn scaling_svg(points: &[ScalingPoint<'_>], title: &str, x_axis: XAxis) -> String {
    assert!(!points.is_empty(), "a figure needs at least one point");
    let mut corpora: Vec<usize> = points.iter().map(|point| point.corpus).collect();
    corpora.sort_unstable();
    corpora.dedup();
    assert!(
        corpora.len() <= COLORS.len(),
        "too many corpora for the palette"
    );

    let (x0, x1) = (LEFT, WIDTH - RIGHT);
    let (y0, y1) = (TOP, HEIGHT - BOTTOM);

    let x_of = |point: &ScalingPoint<'_>| match x_axis {
        XAxis::Samples => point.samples,
        XAxis::Epochs => point.epochs,
    };
    let x_hi = points.iter().map(&x_of).fold(0.0f64, f64::max).max(1e-6);
    let mut kl_lo = f64::INFINITY;
    let mut kl_hi = f64::NEG_INFINITY;
    for point in points {
        kl_lo = kl_lo.min(point.kl);
        kl_hi = kl_hi.max(point.kl);
    }
    let pad = ((kl_hi - kl_lo) * 0.08).max(1e-3);
    let (kl_lo, kl_hi) = (kl_lo - pad, kl_hi + pad);

    let px = |value: f64| x0 + value / x_hi * (x1 - x0);
    let py = |kl: f64| y1 - (kl - kl_lo) / (kl_hi - kl_lo) * (y1 - y0);

    let mut svg = String::new();
    let _ = write!(
        svg,
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">
<style>
.axis{{stroke:#444;stroke-width:1}}
.grid{{stroke:#d8d8d8;stroke-width:1;stroke-dasharray:3 3}}
.tick{{fill:#333;font-family:sans-serif;font-size:12px}}
.label{{fill:#222;font-family:sans-serif;font-size:13px}}
.title{{fill:#111;font-family:sans-serif;font-size:17px;font-weight:600}}
.trend{{fill:none;stroke-width:1.2;opacity:0.75}}
</style>
<rect width="100%" height="100%" fill="#ffffff"/>
<text class="title" x="{cx}" y="28" text-anchor="middle">{title}</text>
"##,
        cx = WIDTH / 2.0,
        title = escape(title),
    );

    for tick in 0..=Y_TICKS {
        let fraction = tick as f64 / Y_TICKS as f64;
        let value = kl_lo + (kl_hi - kl_lo) * fraction;
        let y = py(value);
        let _ = write!(
            svg,
            r##"<line class="grid" x1="{x0}" y1="{y:.1}" x2="{x1}" y2="{y:.1}"/>
<text class="tick" x="{tx}" y="{ty:.1}" text-anchor="end">{value:.3}</text>
"##,
            x0 = x0,
            x1 = x1,
            tx = x0 - 8.0,
            ty = y + 4.0,
            value = value,
        );
    }

    for tick in 0..=X_TICKS {
        let fraction = tick as f64 / X_TICKS as f64;
        let value = x_hi * fraction;
        let x = px(value);
        let _ = write!(
            svg,
            r##"<line class="grid" x1="{x:.1}" y1="{y0}" x2="{x:.1}" y2="{y1}"/>
<text class="tick" x="{x:.1}" y="{ty:.1}" text-anchor="middle">{label}</text>
"##,
            y0 = y0,
            y1 = y1,
            ty = y1 + 20.0,
            label = match x_axis {
                XAxis::Samples if value >= 1000.0 => format!("{:.0}k", value / 1000.0),
                XAxis::Samples => format!("{value:.0}"),
                XAxis::Epochs => format!("{value:.1}"),
            },
        );
    }

    for (index, corpus) in corpora.iter().enumerate() {
        let color = COLORS[index];
        let mut group: Vec<&ScalingPoint<'_>> = points
            .iter()
            .filter(|point| point.corpus == *corpus)
            .collect();
        group.sort_by(|a, b| x_of(a).total_cmp(&x_of(b)));
        // Points at the same x are a cluster, not a trend: joining them would
        // draw a vertical line that reads as if the corpus changed.
        let mut trend = String::new();
        let mut connected = 0usize;
        let mut last_x = f64::NEG_INFINITY;
        for point in &group {
            if x_of(point) <= last_x {
                continue;
            }
            let prefix = if connected == 0 { "" } else { " " };
            let _ = write!(trend, "{prefix}{:.1},{:.1}", px(x_of(point)), py(point.kl));
            connected += 1;
            last_x = x_of(point);
        }
        if connected > 1 {
            let _ = writeln!(
                svg,
                "<polyline class=\"trend\" stroke=\"{color}\" points=\"{trend}\"/>"
            );
        }
        for point in &group {
            let _ = writeln!(
                svg,
                r##"<circle cx="{x:.1}" cy="{y:.1}" r="3.5" fill="{color}"/>"##,
                x = px(x_of(point)),
                y = py(point.kl),
            );
        }
    }

    for (index, corpus) in corpora.iter().enumerate() {
        let legend_y = y0 + 16.0 + index as f64 * 18.0;
        let label = format!("{} positions", thousands(*corpus));
        let _ = write!(
            svg,
            r##"<circle cx="{swatch}" cy="{legend_y}" r="3.5" fill="{color}"/>
<text class="tick" x="{legend_text}" y="{legend_text_y}">{label}</text>
"##,
            swatch = x1 - 218.0,
            legend_y = legend_y,
            legend_text = x1 - 206.0,
            legend_text_y = legend_y + 4.0,
            color = COLORS[index],
            label = label,
        );
    }

    let _ = write!(
        svg,
        r##"<line class="axis" x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}"/>
<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}"/>
<text class="label" x="{xmid:.1}" y="{yaxis:.1}" text-anchor="middle">{xlabel}</text>
<text class="label" transform="translate(26,{ymid:.1}) rotate(-90)" text-anchor="middle">holdout kl</text>
</svg>
"##,
        x0 = x0,
        x1 = x1,
        y0 = y0,
        y1 = y1,
        xmid = (x0 + x1) / 2.0,
        ymid = (y0 + y1) / 2.0,
        yaxis = HEIGHT - 20.0,
        xlabel = match x_axis {
            XAxis::Samples => "training samples",
            XAxis::Epochs => "epochs",
        },
    );
    svg
}

fn thousands(value: usize) -> String {
    let digits = value.to_string();
    let mut out = String::new();
    for (index, ch) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index).is_multiple_of(3) {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// One comparison in a claim figure: a measured value against the value it is
/// claimed to beat, both holdout KL on the same holdout.
#[derive(Debug, Clone, Copy)]
pub struct ClaimPoint<'a> {
    /// What the row says.
    pub label: &'a str,
    /// The measured value.
    pub value: f64,
    /// The value it is compared against.
    pub reference: f64,
}

/// Renders rows of (reference, measured) pairs as a dot plot.
///
/// A claim in this project is a delta against a reference on the same holdout,
/// so the figure is a row per claim: a hollow circle at the reference, a filled
/// circle at the measurement, the signed delta printed beside it, and one shared
/// KL axis. Reading down the column tells the reader whether every claim moves
/// the same way, which no single run's curve can.
pub fn compare_svg(points: &[ClaimPoint<'_>], title: &str) -> String {
    assert!(!points.is_empty(), "a figure needs at least one claim");
    let label_width = 320.0;
    let (x0, x1) = (label_width, WIDTH - RIGHT);
    let (y0, y1) = (TOP, HEIGHT - BOTTOM);

    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for point in points {
        lo = lo.min(point.value.min(point.reference));
        hi = hi.max(point.value.max(point.reference));
    }
    let pad = ((hi - lo) * 0.12).max(1e-3);
    let (lo, hi) = (lo - pad, hi + pad);

    let px = |value: f64| x0 + (value - lo) / (hi - lo) * (x1 - x0);
    let row = |index: usize| {
        let height = (y1 - y0) / points.len() as f64;
        y0 + height * (index as f64 + 0.5)
    };

    let mut svg = String::new();
    let _ = write!(
        svg,
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">
<style>
.axis{{stroke:#444;stroke-width:1}}
.grid{{stroke:#d8d8d8;stroke-width:1;stroke-dasharray:3 3}}
.tick{{fill:#333;font-family:sans-serif;font-size:12px}}
.label{{fill:#222;font-family:sans-serif;font-size:13px}}
.title{{fill:#111;font-family:sans-serif;font-size:17px;font-weight:600}}
.delta{{fill:#555;font-family:sans-serif;font-size:11px}}
</style>
<rect width="100%" height="100%" fill="#ffffff"/>
<text class="title" x="{cx}" y="28" text-anchor="middle">{title}</text>
"##,
        cx = WIDTH / 2.0,
        title = escape(title),
    );

    for tick in 0..=Y_TICKS {
        let fraction = tick as f64 / Y_TICKS as f64;
        let value = lo + (hi - lo) * fraction;
        let x = px(value);
        let _ = write!(
            svg,
            r##"<line class="grid" x1="{x:.1}" y1="{y0}" x2="{x:.1}" y2="{y1}"/>
<text class="tick" x="{x:.1}" y="{ty:.1}" text-anchor="middle">{value:.3}</text>
"##,
            y0 = y0,
            y1 = y1,
            ty = y1 + 20.0,
            value = value,
        );
    }

    for (index, point) in points.iter().enumerate() {
        let y = row(index);
        let reference = px(point.reference);
        let value = px(point.value);
        let delta = point.value - point.reference;
        let _ = write!(
            svg,
            r##"<line x1="{x0:.1}" y1="{y:.1}" x2="{x1:.1}" y2="{y:.1}" stroke="#eeeeee" stroke-width="1"/>
<line x1="{reference:.1}" y1="{y:.1}" x2="{value:.1}" y2="{y:.1}" stroke="#9aa0a6" stroke-width="1.5"/>
<circle cx="{reference:.1}" cy="{y:.1}" r="3.2" fill="none" stroke="#6b7280" stroke-width="1.2"/>
<circle cx="{value:.1}" cy="{y:.1}" r="4" fill="{colour}"/>
<text class="tick" x="{label_x:.1}" y="{label_y:.1}" text-anchor="end">{label}</text>
<text class="delta" x="{value:.1}" y="{delta_y:.1}" text-anchor="middle">{delta:+.4}</text>
"##,
            x0 = x0,
            x1 = x1,
            y = y,
            reference = reference,
            value = value,
            colour = if delta < 0.0 { "#1f6feb" } else { "#d1495b" },
            label_x = x0 - 10.0,
            label_y = y + 4.0,
            delta_y = y - 9.0,
            label = escape(point.label),
            delta = delta,
        );
    }

    let _ = write!(
        svg,
        r##"<line class="axis" x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}"/>
<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}"/>
<text class="label" x="{xmid:.1}" y="{yaxis:.1}" text-anchor="middle">holdout kl</text>
<text class="tick" x="{legend_x:.1}" y="{legend_y:.1}">hollow = reference, filled = measurement</text>
</svg>
"##,
        x0 = x0,
        x1 = x1,
        y0 = y0,
        y1 = y1,
        xmid = (x0 + x1) / 2.0,
        yaxis = HEIGHT - 20.0,
        legend_x = x0 + 8.0,
        legend_y = y0 - 10.0,
    );
    svg
}

/// One point on a measured curve.
#[derive(Debug, Clone, Copy)]
pub struct CurvePoint {
    /// The quantity on the horizontal axis.
    pub x: f64,
    /// The measured value on the vertical axis.
    pub y: f64,
}

/// One labelled curve: a series of measured points.
#[derive(Debug, Clone, Copy)]
pub struct CurveSeries<'a> {
    /// Legend text.
    pub name: &'a str,
    /// The measured points, joined in increasing `x`.
    pub points: &'a [CurvePoint],
}

/// Renders one or more measured curves against a shared pair of axes.
///
/// The scaling figure joins runs of one corpus; the loss figure joins steps of
/// one run. This figure is for a reading whose `x` is neither: a temperature
/// sweep, a table bucketed by teacher entropy, or any other measured curve.
/// Every series is joined in increasing `x`, and the legend keys the names.
pub fn curve_svg(series: &[CurveSeries<'_>], title: &str, x_label: &str, y_label: &str) -> String {
    let series: Vec<CurveSeries<'_>> = series
        .iter()
        .copied()
        .filter(|series| !series.points.is_empty())
        .collect();
    assert!(!series.is_empty(), "a figure needs at least one point");
    assert!(
        series.len() <= COLORS.len(),
        "too many series for the palette"
    );

    let (x0, x1) = (LEFT, WIDTH - RIGHT);
    let (y0, y1) = (TOP, HEIGHT - BOTTOM);

    let mut x_lo = f64::INFINITY;
    let mut x_hi = f64::NEG_INFINITY;
    let mut y_lo = f64::INFINITY;
    let mut y_hi = f64::NEG_INFINITY;
    for point in series.iter().flat_map(|series| series.points.iter()) {
        x_lo = x_lo.min(point.x);
        x_hi = x_hi.max(point.x);
        y_lo = y_lo.min(point.y);
        y_hi = y_hi.max(point.y);
    }
    let (x_lo, x_hi) = if x_hi > x_lo {
        (x_lo, x_hi)
    } else {
        (x_lo - 1.0, x_hi + 1.0)
    };
    let pad = ((y_hi - y_lo) * 0.08).max(1e-3);
    let (y_lo, y_hi) = (y_lo - pad, y_hi + pad);

    let px = |value: f64| x0 + (value - x_lo) / (x_hi - x_lo) * (x1 - x0);
    let py = |value: f64| y1 - (value - y_lo) / (y_hi - y_lo) * (y1 - y0);

    let mut svg = String::new();
    let _ = write!(
        svg,
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">
<style>
.axis{{stroke:#444;stroke-width:1}}
.grid{{stroke:#d8d8d8;stroke-width:1;stroke-dasharray:3 3}}
.tick{{fill:#333;font-family:sans-serif;font-size:12px}}
.label{{fill:#222;font-family:sans-serif;font-size:13px}}
.title{{fill:#111;font-family:sans-serif;font-size:17px;font-weight:600}}
.trend{{fill:none;stroke-width:2}}
</style>
<rect width="100%" height="100%" fill="#ffffff"/>
<text class="title" x="{cx}" y="28" text-anchor="middle">{title}</text>
"##,
        cx = WIDTH / 2.0,
        title = escape(title),
    );

    for tick in 0..=Y_TICKS {
        let fraction = tick as f64 / Y_TICKS as f64;
        let value = y_lo + (y_hi - y_lo) * fraction;
        let y = py(value);
        let _ = write!(
            svg,
            r##"<line class="grid" x1="{x0}" y1="{y:.1}" x2="{x1}" y2="{y:.1}"/>
<text class="tick" x="{tx}" y="{ty:.1}" text-anchor="end">{value:.3}</text>
"##,
            x0 = x0,
            x1 = x1,
            tx = x0 - 8.0,
            ty = y + 4.0,
            value = value,
        );
    }

    for tick in 0..=X_TICKS {
        let fraction = tick as f64 / X_TICKS as f64;
        let value = x_lo + (x_hi - x_lo) * fraction;
        let x = px(value);
        let _ = write!(
            svg,
            r##"<line class="grid" x1="{x:.1}" y1="{y0}" x2="{x:.1}" y2="{y1}"/>
<text class="tick" x="{x:.1}" y="{ty:.1}" text-anchor="middle">{value:.2}</text>
"##,
            y0 = y0,
            y1 = y1,
            ty = y1 + 20.0,
            value = value,
        );
    }

    for (index, series) in series.iter().enumerate() {
        let color = COLORS[index];
        let mut points: Vec<&CurvePoint> = series.points.iter().collect();
        points.sort_by(|a, b| a.x.total_cmp(&b.x));
        let mut line = String::new();
        for (position, point) in points.iter().enumerate() {
            let prefix = if position == 0 { "" } else { " " };
            let _ = write!(line, "{prefix}{:.1},{:.1}", px(point.x), py(point.y));
        }
        let _ = writeln!(
            svg,
            "<polyline class=\"trend\" stroke=\"{color}\" points=\"{line}\"/>"
        );
        for point in &points {
            let _ = writeln!(
                svg,
                r##"<circle cx="{x:.1}" cy="{y:.1}" r="3.5" fill="{color}"/>"##,
                x = px(point.x),
                y = py(point.y),
            );
        }
    }

    for (index, series) in series.iter().enumerate() {
        let legend_y = y0 + 16.0 + index as f64 * 18.0;
        let _ = write!(
            svg,
            r##"<line x1="{swatch_x}" y1="{legend_y}" x2="{swatch_end}" y2="{legend_y}" stroke="{color}" stroke-width="2"/>
<text class="tick" x="{legend_text}" y="{legend_text_y}">{name}</text>
"##,
            swatch_x = x1 - 218.0,
            swatch_end = x1 - 200.0,
            legend_y = legend_y,
            legend_text = x1 - 192.0,
            legend_text_y = legend_y + 4.0,
            color = COLORS[index],
            name = escape(series.name),
        );
    }

    let _ = write!(
        svg,
        r##"<line class="axis" x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}"/>
<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}"/>
<text class="label" x="{xmid:.1}" y="{yaxis:.1}" text-anchor="middle">{xlabel}</text>
<text class="label" transform="translate(26,{ymid:.1}) rotate(-90)" text-anchor="middle">{ylabel}</text>
</svg>
"##,
        x0 = x0,
        x1 = x1,
        y0 = y0,
        y1 = y1,
        xmid = (x0 + x1) / 2.0,
        ymid = (y0 + y1) / 2.0,
        yaxis = HEIGHT - 20.0,
        xlabel = escape(x_label),
        ylabel = escape(y_label),
    );
    svg
}
