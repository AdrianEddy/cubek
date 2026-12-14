//! The cube a measured float candidate may hold ([`SMALL_CUBE_PLANES`](super::SMALL_CUBE_PLANES)).

use super::tests::{float_key, offering_f16};
use super::*;
use cubek_std::devices;

/// The units of the cube `settings` launches the product of `key` with on `hw`, measured or not.
fn cube_units(hw: &Hardware, key: &MatmulKey, settings: MatmulRoutineSettings) -> Option<u32> {
    let problem = key.to_problem(hw)?;
    let prepared = MatmulSettingLauncher::prepare(hw, &problem, settings).ok()?;
    Some(prepared.grid().launch.cube_dim.num_elems())
}

fn cube_staged(hw: &Hardware) -> Vec<MatmulCandidate> {
    CubeStagedMatmulRoutine::settings(hw)
        .into_iter()
        .map(|settings| {
            MatmulCandidate::from_settings(hw.clone(), settings.into(), CandidateGroup::Float)
        })
        .collect()
}

/// On planes wider than 32 lanes, and on a GPU of at most sixteen compute units, a measured float
/// cube holds at most four planes: a setting launching more prepares nothing and estimates
/// nothing, while every smaller one prepares. On 32-lane planes of a larger GPU, as large a cube
/// prepares.
#[test]
fn a_cube_past_four_planes_declines_where_it_is_held() {
    let key = float_key(2048, 2048, 2048);
    let mut few_workers = offering_f16(devices::strix_halo());
    devices::topology(&mut few_workers).num_streaming_multiprocessors = Some(10);
    for held in [offering_f16(devices::cdna_wave64()), few_workers] {
        let four_planes = 4 * held.dispatch_plane_size();
        let (mut declined, mut kept) = (0, 0);
        for candidate in cube_staged(&held) {
            let settings = candidate.settings();
            match cube_units(&held, &key, settings) {
                Some(units) if units > four_planes => {
                    assert!(
                        candidate.prepare(&key).is_none(),
                        "{settings}: {units} units"
                    );
                    assert!(
                        candidate.estimate(&key).is_none(),
                        "{settings}: {units} units"
                    );
                    declined += 1;
                }
                Some(_) => {
                    assert!(candidate.prepare(&key).is_some(), "{settings}");
                    kept += 1;
                }
                None => assert!(candidate.prepare(&key).is_none(), "{settings}"),
            }
        }
        assert!(declined > 0 && kept > 0, "{declined} declined, {kept} kept");
    }

    let large_gpu = offering_f16(devices::strix_halo());
    let large: Vec<_> = cube_staged(&large_gpu)
        .into_iter()
        .filter(|candidate| {
            cube_units(&large_gpu, &key, candidate.settings()).is_some_and(|units| units > 4 * 32)
        })
        .collect();
    assert!(
        !large.is_empty(),
        "no setting launches more than four 32-lane planes"
    );
    for candidate in large {
        assert!(
            candidate.prepare(&key).is_some(),
            "{}",
            candidate.settings()
        );
    }
}
