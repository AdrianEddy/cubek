//! A float routine of the matmul family at one of its settings ([`MatmulRoutineCandidate`]), as a
//! caller that measures the routines lists, launches and identifies it.

use crate::kernels::plan::MatmulCall;
use crate::kernels::tensor::PlainTensor;
use crate::kernels::{
    ListedFor, MatmulBlueprint, MatmulRoutine, MatmulRoutinePrepared, MatmulRoutineProblem,
    MatmulTensors, MatmulTuneKey,
};
use cubecl::CubeDim;
use cubecl::std::tensor::TensorHandle;
use cubecl::tile::launch::Decline;
use cubek_microkernel::matmul::MatmulMicrokernel;
use cubek_std::Hardware;
use cubek_std::routine::{Routine, RoutineCandidate};

/// The most planes' worth of units a measured candidate's cube may hold on a device where a larger
/// cube does not pay for its tuning: one whose planes are wider than 32 lanes, or one of at most
/// [`FEW_WORKERS`] compute units.
///
/// Settings name their cubes in planes, and were chosen on 32-lane planes (CUDA, Metal, wave32
/// RDNA). A 64-lane plane doubles every cube's units, and the registers they hold at once. On a
/// Ryzen 7000's 2-CU Radeon iGPU under Windows' Vulkan driver (wave64), every cube-staged setting
/// of eight or sixteen planes ran 2-20x slower than the ones of one to four: 0.19-1.56 s a dispatch
/// of one 14.5 GFLOP `f16` product, against 75-104 ms. The slowest crossed Windows' 2 s
/// timeout and lost the device in the middle of a tune, and no key's winner, over a whole model
/// run, had more than four planes. On an Apple M4's 10-core GPU the larger cubes took 46% of a cold
/// run's tuning, and the best of the cubes of at most four planes was the winner's time at the
/// median over 126 keys, 3% short of it at worst (5% on an RTX 5090's 69, where tuning is
/// cheap and nothing is held). So there a candidate past it declines, before compiling anything;
/// a routine chosen outright still runs it. The unit routine's default, the autotunes' floor, is
/// within it on every device.
const SMALL_CUBE_PLANES: u32 = 4;

/// The most compute units a GPU [`SMALL_CUBE_PLANES`] holds the measured cubes on has: a GPU this
/// small fills its units with cubes of a few planes, and tunes each candidate slowly.
const FEW_WORKERS: u32 = 16;

/// What a candidate whose cube is past [`SMALL_CUBE_PLANES`] declines with there.
const CUBE_TOO_LARGE_TO_TUNE: Decline = Decline::Unserved {
    why: "a measured cube is held to four planes on planes wider than 32 lanes and on a GPU of \
          few compute units",
};

/// Whether a candidate launching `cube` on `hw` is measured ([`SMALL_CUBE_PLANES`]).
fn measured_on(hw: &Hardware, cube: &CubeDim) -> bool {
    let hardware = &hw.properties.hardware;
    let held = hardware.plane_size_max > 32
        || hardware
            .num_streaming_multiprocessors
            .is_some_and(|workers| workers <= FEW_WORKERS);
    !held || cube.num_elems() <= SMALL_CUBE_PLANES * hw.dispatch_plane_size()
}

/// A float routine at one of its settings, prepared for the device it was listed for: what a
/// caller that measures the routines races, each problem prepared once by every clone.
///
/// These routines snap no cut to a divisor of the problem (a cube overhanging it is masked), so
/// the prepared launch's cube box is the block a setting asks for
/// ([`MatmulRoutinePrepared::cube_block`]).
#[derive(Debug, Clone)]
pub struct MatmulRoutineCandidate<R: Routine> {
    candidate: RoutineCandidate<R>,
}

impl<R: Routine> MatmulRoutineCandidate<R> {
    /// The setting this candidate launches the routine at, which names it.
    pub fn settings(&self) -> &R::Settings {
        self.candidate.settings()
    }
}

impl<R: Routine + Copy> MatmulRoutineCandidate<R> {
    /// Every setting `routine` lists on `hw`, its default first.
    pub fn list(routine: R, hw: &Hardware) -> Vec<Self> {
        RoutineCandidate::list(routine, hw)
            .into_iter()
            .map(|candidate| Self { candidate })
            .collect()
    }

    /// The routine this candidate launches.
    pub fn routine(&self) -> R {
        self.candidate.routine()
    }

    /// `call`'s product by this candidate's routine at its setting: into its destination or into
    /// an output the launch allocates, on the device the candidate was listed for, each problem
    /// prepared once.
    ///
    /// # Errors
    ///
    /// A packed input, which a float routine's settings are not listed for, what the tensors
    /// decline ([`MatmulTensors::writing_into`], [`MatmulTensors::new`]), why the routine
    /// cannot run the product at this setting, and a cube larger than the device measures
    /// ([`SMALL_CUBE_PLANES`]).
    pub fn launch<M: MatmulMicrokernel, SM>(&self, call: MatmulCall) -> Result<TensorHandle, String>
    where
        R: MatmulRoutine<M, SM>,
    {
        ListedFor::Float
            .admits(call.product())
            .map_err(|decline| format!("{decline:?}"))?;
        let settings = self.settings();
        let destination = call.destination;
        let (lhs, rhs) = (call.lhs.tensor, call.rhs.tensor);
        let tensors = match &destination {
            Some(destination) => MatmulTensors::writing_into(
                &call.client,
                lhs,
                rhs,
                PlainTensor::of_handle(destination.clone()),
                R::ROWS_KIND,
            ),
            None => MatmulTensors::new(&call.client, lhs, rhs, R::ROWS_KIND),
        };
        let launched = tensors.and_then(|tensors| {
            let (blueprint, grid) = self.candidate.prepare(&tensors.problem())?;
            if !measured_on(self.candidate.hardware(), &grid.launch.cube_dim) {
                return Err(CUBE_TOO_LARGE_TO_TUNE);
            }
            self.routine()
                .dispatch_into_buffer(&tensors, blueprint, grid)?;
            Ok(match destination {
                Some(destination) => destination,
                None => tensors
                    .into_out()
                    .expect("a launch allocating its output hands it back"),
            })
        });
        launched.map_err(|why| format!("{settings} does not serve this problem: {why:?}"))
    }
}

impl<R, M: MatmulMicrokernel, SM> MatmulRoutineCandidate<R>
where
    R: Routine<Problem = MatmulRoutineProblem, Microkernel = M, Blueprint = MatmulBlueprint<M, SM>>,
{
    /// The launch this candidate prepares for the problem `key` describes, or `None` where the
    /// key names a packed input, which a float routine does not read, the routine declines the
    /// problem on the device it was listed for, or its cube is larger than the device measures
    /// ([`SMALL_CUBE_PLANES`]).
    ///
    /// # Guarantees
    ///
    /// Where it is `None`, [`launch`](Self::launch) declines the key's products before compiling
    /// anything.
    pub fn prepared(&self, key: &MatmulTuneKey) -> Option<MatmulRoutinePrepared<M, SM>> {
        if key.is_packed() {
            return None;
        }
        let problem = MatmulRoutineProblem::from(&key.shape());
        let (blueprint, cube_dim) = self.candidate.launch_of(&problem)?;
        measured_on(self.candidate.hardware(), &cube_dim)
            .then(|| MatmulRoutinePrepared::new(blueprint, cube_dim))
    }
}

#[cfg(test)]
mod cap_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{
        CubeShuffleMatmulRoutine, CubeStagedMatmulRoutine, MatmulBatching, OperandKey,
        PlaneShuffleMatmulRoutine, UnitRegistersMatmulRoutine,
    };
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    use cubecl::tile::Dimension;
    use cubek_std::devices;
    use cubek_std::layout::BindingOrder;
    use cubek_std::matmul_dimensions::{K, N};

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    /// `hw` offering the `16×16×16` `f16` instruction summed in `f32`.
    pub(super) fn offering(hw: Hardware) -> Hardware {
        devices::offering_cmma(
            hw,
            [MmaConfig {
                a_type: F16,
                b_type: F16,
                cd_type: F32,
                m: 16,
                n: 16,
                k: 16,
            }],
        )
    }

    /// A key over an `f16` `m × k @ k × n` product of `batch` batches, row-major.
    pub(super) fn key(batch: usize, m: usize, n: usize, k: usize) -> MatmulTuneKey {
        MatmulTuneKey::new(
            F16,
            k,
            n,
            m,
            batch,
            OperandKey::float(Some(K), MatmulBatching::new(&[batch])),
            OperandKey::float(Some(N), MatmulBatching::new(&[batch])),
        )
    }

    /// A key over an `f16` product of `batch` batches of `m` rows against a `k × n` rhs whose
    /// buffer runs along `rhs`.
    fn rows_key(batch: usize, m: usize, n: usize, k: usize, rhs: Dimension) -> MatmulTuneKey {
        MatmulTuneKey::new(
            F16,
            k,
            n,
            m,
            batch,
            OperandKey::float(Some(K), MatmulBatching::new(&[batch])),
            OperandKey::float(Some(rhs), MatmulBatching::Shared),
        )
    }

    #[test]
    fn a_candidate_per_setting_the_default_first() {
        let hw = offering(devices::strix_halo());
        let listed: Vec<_> = MatmulRoutineCandidate::list(CubeStagedMatmulRoutine, &hw)
            .iter()
            .map(|candidate| *candidate.settings())
            .collect();
        assert_eq!(listed, CubeStagedMatmulRoutine::settings(&hw));
        let listed: Vec<_> = MatmulRoutineCandidate::list(PlaneShuffleMatmulRoutine, &hw)
            .iter()
            .map(|candidate| *candidate.settings())
            .collect();
        assert_eq!(listed, PlaneShuffleMatmulRoutine::settings(&hw));
    }

    /// A col rhs is read where it lies, so the key that names one prepares the launch its
    /// tensors will: the cube routine's cmma fragment and the unit routine's register block both
    /// bind it in its buffer's order, in vectors along `K`.
    #[test]
    fn a_col_rhs_key_prepares_the_launch_its_tensors_will() {
        let col = MatmulTuneKey::new(
            F16,
            256,
            256,
            256,
            1,
            OperandKey::float(Some(K), MatmulBatching::Shared),
            OperandKey::float(Some(K), MatmulBatching::Shared),
        );
        let hw = offering(devices::strix_halo());
        let cube = MatmulRoutineCandidate::list(CubeStagedMatmulRoutine, &hw).swap_remove(0);
        let prepared = cube.prepared(&col).expect("runs here");
        let in_buffer_order = prepared.blueprint();
        assert_eq!(
            in_buffer_order.microkernel.orders().rhs,
            BindingOrder::InBufferOrder
        );
        assert!(in_buffer_order.widths.rhs > 1);

        let unit = MatmulRoutineCandidate::list(UnitRegistersMatmulRoutine, &hw).swap_remove(0);
        let prepared = unit.prepared(&col).expect("runs here");
        let merged = prepared.blueprint();
        assert_eq!(merged.microkernel.orders().rhs, BindingOrder::InBufferOrder);
        assert!(merged.widths.rhs > 1);
    }

    /// On devices a dev machine cannot show: the unit routine's default, the family's floor,
    /// prepares everywhere, and so does each of its other settings but one whose cube is larger
    /// than the device measures ([`SMALL_CUBE_PLANES`]). A CPU holds fewer units a cube than one
    /// cube routine's cube of planes, so there the cube routine declines, and planes of no single
    /// width hold no fragment.
    #[test]
    fn every_device_keeps_the_floor() {
        let key = key(1, 2048, 2048, 2048);
        let problem = MatmulRoutineProblem::from(&key.shape());
        let mut few_workers = offering(devices::strix_halo());
        devices::topology(&mut few_workers).num_streaming_multiprocessors = Some(10);
        for hw in [
            offering(devices::rdna_range()),
            offering(devices::cdna_wave64()),
            few_workers,
            devices::wgpu_no_subgroups(),
            devices::cpu_12(),
        ] {
            let units = MatmulRoutineCandidate::list(UnitRegistersMatmulRoutine, &hw);
            assert!(units[0].prepared(&key).is_some(), "{}", units[0].settings());
            for unit in units {
                let (_, cube) = unit
                    .candidate
                    .launch_of(&problem)
                    .expect("the unit routine prepares everywhere");
                assert_eq!(
                    unit.prepared(&key).is_some(),
                    measured_on(&hw, &cube),
                    "{}",
                    unit.settings()
                );
            }
        }
        let cpu = MatmulRoutineCandidate::list(CubeStagedMatmulRoutine, &devices::cpu_12())
            .swap_remove(0);
        assert!(cpu.prepared(&key).is_none());
        let rdna = offering(devices::rdna_range());
        let lead = MatmulRoutineCandidate::list(CubeStagedMatmulRoutine, &rdna).swap_remove(0);
        assert!(lead.prepared(&key).is_none());
    }

    /// A batched key prepares a batched launch: the batch is distributed to cubes, not dropped.
    #[test]
    fn a_batched_key_distributes_its_batch() {
        let problem = MatmulRoutineProblem::from(&key(8, 256, 256, 256).shape());
        assert_eq!(problem.batches, [8]);
        let hw = offering(devices::strix_halo());
        let lead = MatmulRoutineCandidate::list(CubeStagedMatmulRoutine, &hw).swap_remove(0);
        let single = lead.prepared(&key(1, 256, 256, 256)).expect("runs here");
        let batched = lead.prepared(&key(8, 256, 256, 256)).expect("runs here");
        assert_ne!(
            single.blueprint().partitioning,
            batched.blueprint().partitioning
        );
    }

    /// A key's batches are read as rows against one rhs, as the whole-rows tensors merge an
    /// lhs's leading dims.
    #[test]
    fn a_keys_batches_are_read_as_rows() {
        let plane = MatmulRoutineCandidate::list(PlaneShuffleMatmulRoutine, &devices::strix_halo())
            .swap_remove(0);
        let prepared = plane
            .prepared(&rows_key(2, 4, 2048, 2048, K))
            .expect("eight rows against a col rhs run here");
        assert_eq!(prepared.blueprint().microkernel.rows, 8);
    }

    /// A shuffle routine prepares no launch for a packed rhs, which a float setting does not read,
    /// for more rows than a work item holds, or on a device that commits to no plane width.
    #[test]
    fn a_shuffle_prepares_nothing_it_cannot_run() {
        use crate::kernels::select::problem::OperandKind;
        use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue, ScaleDtype};
        let scheme = QuantScheme::default()
            .with_value(QuantValue::Q4S)
            .per_block([32, 1], ScaleDtype::F16)
            .with_store(QuantStore::PackedU32(1));
        let packed = MatmulTuneKey::new(
            F16,
            2048,
            2048,
            1,
            1,
            OperandKey::float(Some(K), MatmulBatching::Shared),
            OperandKey {
                kind: OperandKind::Quantized(scheme),
                ..OperandKey::float(Some(K), MatmulBatching::Shared)
            },
        );
        let cases = [
            (devices::strix_halo(), packed),
            (devices::strix_halo(), rows_key(1, 16, 2048, 2048, K)),
            (devices::wgpu_no_subgroups(), rows_key(1, 1, 2048, 2048, K)),
        ];
        for (hw, key) in cases {
            for plane in MatmulRoutineCandidate::list(PlaneShuffleMatmulRoutine, &hw) {
                assert!(plane.prepared(&key).is_none(), "{}", plane.settings());
            }
            for cube in MatmulRoutineCandidate::list(CubeShuffleMatmulRoutine, &hw) {
                assert!(cube.prepared(&key).is_none(), "{}", cube.settings());
            }
        }
    }
}
