//! A run's loss curve as an SVG.
//!
//! The figure is drawn from `metrics.csv` alone, so any run — finished,
//! interrupted, or produced on another machine — can be plotted later with
//! `chess-distill plot --run <dir>`.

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

/// Renders the loss history as a standalone SVG document.
pub fn loss_svg(points: &[MetricPoint], title: &str) -> String {
    assert!(!points.is_empty(), "a figure needs at least one point");
    let (x0, x1) = (LEFT, WIDTH - RIGHT);
    let (y0, y1) = (TOP, HEIGHT - BOTTOM);

    let step_lo = points.iter().map(|p| p.step).min().unwrap_or(0) as f64;
    let step_hi = points.iter().map(|p| p.step).max().unwrap_or(0) as f64;
    let (step_lo, step_hi) = if step_hi > step_lo {
        (step_lo, step_hi)
    } else {
        (step_lo - 1.0, step_hi + 1.0)
    };

    let loss_lo = points
        .iter()
        .map(|p| p.loss as f64)
        .fold(f64::INFINITY, f64::min);
    let loss_hi = points
        .iter()
        .map(|p| p.loss as f64)
        .fold(f64::NEG_INFINITY, f64::max);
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
.curve{{fill:none;stroke:#1f6feb;stroke-width:2}}
.raw{{fill:none;stroke:#a8c7fa;stroke-width:1}}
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

    let stride = points.len().div_ceil(MAX_POINTS).max(1);
    let mut sampled: Vec<usize> = (0..points.len()).step_by(stride).collect();
    if sampled.last() != Some(&(points.len() - 1)) {
        sampled.push(points.len() - 1);
    }
    let losses: Vec<f64> = points.iter().map(|point| point.loss as f64).collect();
    let mean = exponential_mean(&losses, SMOOTH_WINDOW);

    let mut raw = String::new();
    let mut smoothed = String::new();
    for (position, index) in sampled.iter().enumerate() {
        let prefix = if position == 0 { "" } else { " " };
        let step = px(points[*index].step as f64);
        let _ = write!(raw, "{prefix}{step:.1},{:.1}", py(losses[*index]));
        let _ = write!(smoothed, "{prefix}{step:.1},{:.1}", py(mean[*index]));
    }

    let legend_x = x1 - 226.0;
    let legend_y = y0 + 16.0;
    let _ = write!(
        svg,
        r##"<polyline class="raw" points="{raw}"/>
<polyline class="curve" points="{smoothed}"/>
<line class="raw" x1="{legend_x}" y1="{legend_y}" x2="{legend_x_end}" y2="{legend_y}"/>
<text class="tick" x="{legend_text}" y="{legend_y1}">loss</text>
<line class="curve" x1="{legend_x}" y1="{legend_y2}" x2="{legend_x_end}" y2="{legend_y2}"/>
<text class="tick" x="{legend_text}" y="{legend_y3}">mean, {SMOOTH_WINDOW} steps</text>
<line class="axis" x1="{x0}" y1="{y1}" x2="{x1}" y2="{y1}"/>
<line class="axis" x1="{x0}" y1="{y0}" x2="{x0}" y2="{y1}"/>
<text class="label" x="{xmid:.1}" y="{yaxis:.1}" text-anchor="middle">step</text>
<text class="label" transform="translate(26,{ymid:.1}) rotate(-90)" text-anchor="middle">loss</text>
</svg>
"##,
        legend_x_end = legend_x + 18.0,
        legend_text = legend_x + 26.0,
        legend_y1 = legend_y + 4.0,
        legend_y2 = legend_y + 18.0,
        legend_y3 = legend_y + 22.0,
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
            })
            .collect()
    }

    fn series(svg: &str, class: &str) -> Vec<f64> {
        svg.split(&format!("class=\"{class}\" points=\""))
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
    fn draws_a_raw_and_a_smoothed_curve() {
        let svg = loss_svg(&points(10), "training loss");
        assert!(svg.starts_with("<svg"));
        assert!(svg.trim_end().ends_with("</svg>"));
        assert_eq!(svg.matches("<polyline").count(), 2);
        assert!(svg.contains(">step<") && svg.contains(">loss<"));

        let raw = series(&svg, "raw");
        assert_eq!(raw.len(), 20);
        assert!(raw.iter().step_by(2).all(|x| (78.0..=932.0).contains(x)));
        assert!(
            raw.iter()
                .skip(1)
                .step_by(2)
                .all(|y| (56.0..=478.0).contains(y))
        );

        // The running mean starts at the first loss and lags behind it.
        let smoothed = series(&svg, "curve");
        assert_eq!(smoothed.len(), 20);
        assert_eq!(smoothed[1], raw[1]);
        assert!(smoothed.last() < raw.last());
    }

    #[test]
    fn long_histories_are_thinned_but_keep_the_last_point() {
        let svg = loss_svg(&points(50_000), "training loss");
        let raw = series(&svg, "raw");
        assert!(raw.len() / 2 <= MAX_POINTS + 1, "{} points", raw.len() / 2);
        assert!(raw.len() / 2 > 1_000);
    }

    #[test]
    fn a_single_point_still_renders() {
        let svg = loss_svg(&points(1), "training loss");
        assert!(svg.contains("<polyline"));
    }

    #[test]
    fn titles_are_escaped() {
        let svg = loss_svg(&points(3), "run <a> & b");
        assert!(svg.contains("run &lt;a&gt; &amp; b"));
    }
}
