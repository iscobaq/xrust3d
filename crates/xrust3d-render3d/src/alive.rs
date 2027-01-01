//! Eyes that blink and look around (`"alive"` in the plan). A face is one flat drawing, so its two eyes are
//! found once, when it is loaded, and the shader squeezes and shifts only what is inside them.

use crate::models::hash01;
use xrust3d_core::plan::ResolvedActor;

/// Centre and half size of each eye on the drawing, from 0 to 1; zero size = that eye does not open or close.
pub type Eyes = [[f32; 4]; 2];

const SIDE: usize = 128;

struct Blob {
    lo: [usize; 2],
    hi: [usize; 2],
    dark: usize,
    n: usize,
}

/// Finds the open eyes of a face drawing: the two tall shapes with ink, one on each side of the middle.
pub fn find_eyes(rgba: &[u8], w: usize, h: usize) -> Eyes {
    let at = |x: usize, y: usize| -> [i32; 4] {
        let i = (y * h / SIDE * w + x * w / SIDE) * 4;
        std::array::from_fn(|k| i32::from(rgba[i + k]))
    };
    // Tears, drops of sweat and blush touch the eyes but are not part of them.
    let part = |x: usize, y: usize| {
        let [r, g, b, a] = at(x, y);
        a > 110 && !(b > r + 70 && r + g + b > 420) && !(r > g + 38 && r > 190 && b > 110)
    };
    let mut seen = vec![false; SIDE * SIDE];
    let mut blobs: Vec<Blob> = Vec::new();
    let low = SIDE * 62 / 100;
    for y0 in 0..low {
        for x0 in 0..SIDE {
            if seen[y0 * SIDE + x0] || !part(x0, y0) {
                continue;
            }
            let mut b = Blob { lo: [x0, y0], hi: [x0, y0], dark: 0, n: 0 };
            let mut todo = vec![(x0, y0)];
            seen[y0 * SIDE + x0] = true;
            while let Some((x, y)) = todo.pop() {
                b.n += 1;
                b.lo = [b.lo[0].min(x), b.lo[1].min(y)];
                b.hi = [b.hi[0].max(x), b.hi[1].max(y)];
                let [r, g, bl, _] = at(x, y);
                b.dark += usize::from(r + g + bl < 240);
                for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                    let (x, y) = (x as i32 + dx, y as i32 + dy);
                    if x < 0 || y < 0 || x >= SIDE as i32 || y >= low as i32 {
                        continue;
                    }
                    let i = y as usize * SIDE + x as usize;
                    if !seen[i] && part(x as usize, y as usize) {
                        seen[i] = true;
                        todo.push((x as usize, y as usize));
                    }
                }
            }
            blobs.push(b);
        }
    }
    let size = |b: &Blob| [(b.hi[0] - b.lo[0] + 1) as f32 / SIDE as f32, (b.hi[1] - b.lo[1] + 1) as f32 / SIDE as f32];
    let open = |b: &&Blob| {
        let [bw, bh] = size(b);
        let full = b.n as f32 / ((b.hi[0] - b.lo[0] + 1) * (b.hi[1] - b.lo[1] + 1)) as f32;
        // A brow is thin or empty inside its box; a shut eye is an arc.
        (0.07..0.36).contains(&bw) && (0.055..0.40).contains(&bh) && full > 0.46 && b.dark * 14 > b.n
    };
    let middle = |b: &Blob| (b.lo[0] + b.hi[0] + 1) as f32 / 2.0 / SIDE as f32;
    let pick = |left: bool| {
        blobs
            .iter()
            .filter(open)
            .filter(|b| (middle(b) < 0.5) == left && (middle(b) - 0.5).abs() > 0.08)
            .max_by_key(|b| b.n)
            .map(|b| {
                let [bw, bh] = size(b);
                [middle(b), (b.lo[1] + b.hi[1] + 1) as f32 / 2.0 / SIDE as f32, bw * 0.5 + 0.008, bh * 0.5 + 0.008]
            })
    };
    match (pick(true), pick(false)) {
        (Some(l), Some(r)) => {
            // Something stuck to one eye makes it look bigger than it is: copy the other one.
            let flip = |e: [f32; 4]| [1.0 - e[0], e[1], e[2], e[3]];
            let area = |e: &[f32; 4]| e[2] * e[3];
            if area(&l) > area(&r) * 2.6 { [flip(r), r] } else if area(&r) > area(&l) * 2.6 { [l, flip(l)] } else { [l, r] }
        }
        // One eye winks: the other still blinks.
        (l, r) => [l.unwrap_or([0.0; 4]), r.unwrap_or([0.0; 4])],
    }
}

/// How shut the lids are `d` frames (at 30) after they start: quick down, slower up.
fn blink(d: f32) -> f32 {
    if d <= 0.0 || d >= 7.4 {
        return 0.0;
    }
    let s = |x: f32| x.clamp(0.0, 1.0).powi(2) * (3.0 - 2.0 * x.clamp(0.0, 1.0));
    if d < 3.2 { s(d / 2.2) } else { 1.0 - s((d - 3.2) / 4.2) }
}

/// Lids of an actor, 0 open to 1 shut.
pub fn lids(a: &ResolvedActor, frame: f32) -> f32 {
    if a.alive == 0.0 {
        return 0.0;
    }
    let tick = a.fps as f32 / 30.0;
    let who = if a.who.is_empty() { &a.name } else { &a.who };
    let seed = who.bytes().fold(7u32, |h, b| h.wrapping_mul(31).wrapping_add(u32::from(b)));
    let t = frame / tick + (seed % 97) as f32;
    let every = 84.0 + (seed % 23) as f32;
    let n = (t / every).floor() as u32;
    let at = |n: u32| n as f32 * every + hash01(seed, n, 1) * every * 0.6;
    let mut shut = blink(t - at(n));
    if hash01(seed, n, 2) > 0.78 {
        shut = shut.max(blink(t - at(n) - 9.0));
    }
    // A new expression comes in behind the lids, never in one frame.
    let from = a.window.map_or(0, |w| w[0]);
    for w in a.faces.windows(2).filter(|w| w[1].1 != w[0].1 && w[1].0 > from + 2) {
        shut = shut.max(blink((frame - w[1].0 as f32) / tick + 2.6));
    }
    shut
}

#[cfg(test)]
mod tests {
    use super::*;

    fn face(eyes: &[(f32, f32, f32, f32)]) -> Vec<u8> {
        let mut px = vec![0u8; 256 * 256 * 4];
        for y in 0..256 {
            for x in 0..256 {
                let (u, v) = (x as f32 / 256.0, y as f32 / 256.0);
                let i = (y * 256 + x) * 4;
                for (cx, cy, rx, ry) in eyes {
                    let d = ((u - cx) / rx).hypot((v - cy) / ry);
                    if d < 1.0 {
                        px[i..i + 4].copy_from_slice(&if d > 0.8 || d < 0.25 { [12, 12, 16, 255] } else { [255; 4] });
                    }
                }
                // Brows and mouth.
                if (v - 0.12).abs() < 0.015 && (u - 0.5).abs() > 0.12 && (u - 0.5).abs() < 0.4 || (v - 0.75).abs() < 0.05 && (u - 0.5).abs() < 0.2 {
                    px[i..i + 4].copy_from_slice(&[12, 12, 16, 255]);
                }
            }
        }
        px
    }

    #[test]
    fn eyes_are_found_and_shut_ones_left_alone() {
        let [l, r] = find_eyes(&face(&[(0.27, 0.38, 0.13, 0.15), (0.73, 0.38, 0.13, 0.15)]), 256, 256);
        for (e, x) in [(l, 0.27), (r, 0.73)] {
            assert!((e[0] - x).abs() < 0.02 && (e[1] - 0.38).abs() < 0.02 && (0.12..0.16).contains(&e[2]) && (0.14..0.18).contains(&e[3]), "{e:?}");
        }
        assert_eq!(find_eyes(&face(&[(0.27, 0.38, 0.13, 0.02), (0.73, 0.38, 0.13, 0.02)]), 256, 256), [[0.0; 4]; 2]);
    }

    #[test]
    fn everybody_blinks_now_and_then_and_behind_every_change_of_face() {
        let mut a = crate::anim::test_actor();
        a.window = Some([0, 600]);
        assert_eq!(lids(&a, 50.0), 0.0);
        a.alive = 1.0;
        a.faces = vec![(0, "a".into()), (300, "b".into())];
        let shut = (0..600).filter(|f| lids(&a, *f as f32) > 0.9).count();
        assert!((5..40).contains(&shut), "{shut}");
        assert!(lids(&a, 300.0) > 0.98);
        for i in 0..6000 {
            assert!((lids(&a, i as f32 * 0.1) - lids(&a, i as f32 * 0.1 + 0.1)).abs() < 0.12);
        }
    }
}
