//! The cube a measured candidate may hold ([`SMALL_CUBE_PLANES`](super::SMALL_CUBE_PLANES)).

use super::tests::{key, offering};
use super::*;
use crate::kernels::CubeStagedMatmulRoutine;
use cubek_std::devices;

/// On planes wider than 32 lanes, and on a GPU of at most sixteen compute units, a measured cube
/// holds at most four planes: a setting launching more prepares nothing and declines, while every
/// smaller one it prepares runs. On 32-lane planes of a larger GPU, as large a cube runs.
#[test]
fn a_cube_past_four_planes_declines_where_it_is_held() {
    let key = key(1, 2048, 2048, 2048);
    let problem = MatmulRoutineProblem::from(&key.shape());
    let units = |candidate: &MatmulRoutineCandidate<CubeStagedMatmulRoutine>| {
        candidate
            .candidate
            .launch_of(&problem)
            .map(|(_, cube)| cube.num_elems())
    };
    let mut few_workers = offering(devices::strix_halo());
    devices::topology(&mut few_workers).num_streaming_multiprocessors = Some(10);
    for held in [offering(devices::cdna_wave64()), few_workers] {
        let four_planes = 4 * held.dispatch_plane_size();
        let (mut declined, mut kept) = (0, 0);
        for candidate in MatmulRoutineCandidate::list(CubeStagedMatmulRoutine, &held) {
            let settings = candidate.settings();
            match units(&candidate) {
                Some(units) if units > four_planes => {
                    assert!(
                        candidate.prepared(&key).is_none(),
                        "{settings}: {units} units"
                    );
                    declined += 1;
                }
                Some(_) => {
                    assert!(candidate.prepared(&key).is_some(), "{settings}");
                    kept += 1;
                }
                None => assert!(candidate.prepared(&key).is_none(), "{settings}"),
            }
        }
        assert!(declined > 0 && kept > 0, "{declined} declined, {kept} kept");
    }

    let large_gpu = offering(devices::strix_halo());
    let large: Vec<_> = MatmulRoutineCandidate::list(CubeStagedMatmulRoutine, &large_gpu)
        .into_iter()
        .filter(|candidate| units(candidate).is_some_and(|units| units > 4 * 32))
        .collect();
    assert!(
        !large.is_empty(),
        "no setting launches more than four 32-lane planes"
    );
    for candidate in large {
        assert!(
            candidate.prepared(&key).is_some(),
            "{}",
            candidate.settings()
        );
    }
}
