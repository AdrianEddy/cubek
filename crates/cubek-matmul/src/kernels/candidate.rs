//! Unified non-generic [`MatmulCandidate`] for external autotuners and benchmarks.

use crate::kernels::executor::decode_operand;
use crate::kernels::prepared::MatmulSettingLauncher;
use crate::kernels::tensor::{StoredRead, StoredTensor};
use crate::kernels::{
    CandidateGroup, CubeShuffleMatmulRoutine, CubeStagedFillerMatmulRoutine,
    CubeStagedMatmulRoutine, CubeStagedTmaStoredMatmulRoutine, CubeStagedWgmmaMatmulRoutine,
    HypercubeLastArrivalMatmulRoutine, MatmulKey, MatmulPrepared, MatmulRace,
    MatmulRoutineSettings, MatmulSink, MatmulTensors, PlaneShuffleMatmulRoutine, TensorDequantizer,
    UnitRegistersMatmulRoutine, UnitWholeKMatmulRoutine,
};
use cubecl::tile::Geometry;
use cubecl::tile::launch::Decline;
use cubek_microkernel::matmul::MatmulOperand;
use cubek_std::Hardware;
use cubek_std::microkernel::KernelEstimate;
use cubek_std::routine::Routine;

/// Declined by [`MatmulCandidate::launch_activation_decoded`] when `lhs` is already float or `rhs`
/// is float (so decoding `lhs` would leave a float product that a packed candidate cannot run).
const ACTIVATION_DECODE_UNNECESSARY: Decline = Decline::Unserved {
    why: "activation-decoded packed launch requires a packed lhs beside a packed rhs",
};

/// The most planes' worth of units a measured float candidate's cube may hold on a device where a
/// larger cube does not pay for its tuning: one whose planes are wider than 32 lanes, or one of at
/// most [`FEW_WORKERS`] compute units.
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
/// cheap and nothing is held). So there a candidate past it declines a float product, before
/// compiling anything; a setting launched outright ([`MatmulCandidate::prepare_sink`], the
/// executor) still runs it. The unit routine's default, the autotunes' floor, is within it on every
/// device. Packed products, measured on no such device, are not held.
const SMALL_CUBE_PLANES: u32 = 4;

/// The most compute units a GPU [`SMALL_CUBE_PLANES`] holds the measured cubes on has: a GPU this
/// small fills its units with cubes of a few planes, and tunes each candidate slowly.
const FEW_WORKERS: u32 = 16;

/// What a float candidate whose cube is past [`SMALL_CUBE_PLANES`] declines with there.
const CUBE_TOO_LARGE_TO_TUNE: Decline = Decline::Unserved {
    why: "a measured cube is held to four planes on planes wider than 32 lanes and on a GPU of \
          few compute units",
};

/// Whether `prepared`, launched on `hw`, is measured ([`SMALL_CUBE_PLANES`]).
fn measured_on(hw: &Hardware, prepared: &MatmulPrepared) -> bool {
    let hardware = &hw.properties.hardware;
    let held = hardware.plane_size_max > 32
        || hardware
            .num_streaming_multiprocessors
            .is_some_and(|workers| workers <= FEW_WORKERS);
    !held
        || prepared.grid().launch.cube_dim.num_elems()
            <= SMALL_CUBE_PLANES * hw.dispatch_plane_size()
}

/// Non-generic candidate unifying float and packed matmul routines for autotuning.
///
/// Every candidate carries its target [`Hardware`], its [`MatmulRoutineSettings`], and the
/// [`CandidateGroup`] (`Float`, `Packed`, or `Either`) it was listed for.
#[derive(Clone, Debug)]
pub struct MatmulCandidate {
    hw: Hardware,
    settings: MatmulRoutineSettings,
    group: CandidateGroup,
}

impl MatmulCandidate {
    /// Constructs a candidate for one routine setting on `hw` serving `group`.
    pub fn from_settings(
        hw: Hardware,
        settings: MatmulRoutineSettings,
        group: CandidateGroup,
    ) -> Self {
        Self {
            hw,
            settings,
            group,
        }
    }

    /// Lists every float and packed matmul candidate worth measuring on `hw`, merging duplicates
    /// that appear in both lists under [`CandidateGroup::Either`].
    pub fn list(hw: &Hardware) -> Vec<Self> {
        let mut float = Vec::new();
        float.extend(
            UnitRegistersMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            UnitWholeKMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            PlaneShuffleMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            CubeShuffleMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            CubeStagedMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            CubeStagedFillerMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            CubeStagedTmaStoredMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            CubeStagedWgmmaMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            HypercubeLastArrivalMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );

        let mut packed = Vec::new();
        packed.extend(
            PlaneShuffleMatmulRoutine::packed_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            CubeShuffleMatmulRoutine::packed_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            CubeStagedMatmulRoutine::packed_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            CubeStagedMatmulRoutine::block_scaled_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            CubeStagedFillerMatmulRoutine::packed_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            CubeStagedTmaStoredMatmulRoutine::block_scaled_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            HypercubeLastArrivalMatmulRoutine::packed_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            HypercubeLastArrivalMatmulRoutine::block_scaled_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );

        Self::merge_groups(hw, float, packed)
    }

    /// Lists the candidates competing in `race` on `hw`.
    pub fn list_for(hw: &Hardware, race: MatmulRace) -> Vec<Self> {
        match race {
            MatmulRace::FewRows => Self::list_few_rows(hw),
            MatmulRace::ManyRows => Self::list_many_rows(hw),
            MatmulRace::BlockScaled => Self::list_block_scaled(hw),
            MatmulRace::FewRowsBlockScaled => Self::list_few_rows_block_scaled(hw),
        }
    }

    /// Routine settings this candidate runs.
    pub fn settings(&self) -> MatmulRoutineSettings {
        self.settings
    }

    /// Input kinds this candidate is listed for.
    pub fn group(&self) -> CandidateGroup {
        self.group
    }

    /// Human-readable candidate name (matches `settings.to_string()`).
    pub fn name(&self) -> String {
        self.settings.to_string()
    }

    /// Pure preparation for `key`, returning `None` if this candidate's group or routine declines,
    /// or if its cube is larger than the device measures for a float product
    /// ([`SMALL_CUBE_PLANES`]).
    ///
    /// # Guarantees
    ///
    /// - Touches no GPU handle and performs no allocations on the device.
    pub fn prepare(&self, key: &MatmulKey) -> Option<MatmulPrepared> {
        self.group.admits(key.is_packed()).ok()?;
        let problem = key.to_problem(&self.hw)?;
        let prepared = MatmulSettingLauncher::prepare(&self.hw, &problem, self.settings).ok()?;
        self.measures(key.is_packed(), &prepared)
            .then_some(prepared)
    }

    /// Cost estimate for `key`, returning `None` if this candidate declines `key`.
    pub fn estimate(&self, key: &MatmulKey) -> Option<KernelEstimate> {
        let problem = key.to_problem(&self.hw)?;
        Some(self.prepare(key)?.estimate(&problem))
    }

    /// Prepares and launches this candidate on `tensors`, returning structured [`Decline`] errors.
    ///
    /// # Assumptions
    ///
    /// - `tensors` lives on a client matching this candidate's [`Hardware`].
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if this candidate's [`CandidateGroup`] does not admit the operands'
    /// kind, if the underlying routine declines or fails descriptor binding, or if its cube is
    /// larger than the device measures for a float product ([`SMALL_CUBE_PLANES`]).
    pub fn launch(&self, tensors: &MatmulTensors) -> Result<(), Decline> {
        let is_packed =
            tensors.lhs().read() != StoredRead::Float || tensors.rhs().read() != StoredRead::Float;
        self.group.admits(is_packed)?;
        let tensors = tensors.as_rows_kind(MatmulSettingLauncher::rows_kind(self.settings))?;
        let prepared = MatmulSettingLauncher::prepare(&self.hw, &tensors.problem(), self.settings)?;
        if !self.measures(is_packed, &prepared) {
            return Err(CUBE_TOO_LARGE_TO_TUNE);
        }
        prepared.launch(&tensors)
    }

    /// Prepares this candidate for a caller-bound sink over `tensors`.
    ///
    /// # Errors
    ///
    /// As [`launch`](Self::launch).
    pub fn prepare_sink(&self, tensors: MatmulTensors<Geometry>) -> Result<MatmulSink, Decline> {
        let is_packed =
            tensors.lhs().read() != StoredRead::Float || tensors.rhs().read() != StoredRead::Float;
        self.group.admits(is_packed)?;
        MatmulSink::prepare(&self.hw, tensors, self.settings)
    }

    /// Decodes a packed `lhs` first and launches this packed candidate against the remaining
    /// packed `rhs`.
    ///
    /// # Guarantees
    ///
    /// - Checks both operands before decoding so a non-packed `lhs` or `rhs` (including float or
    ///   contraction-constant scaled FP8) declines immediately without launching a wasted GPU
    ///   decode kernel.
    ///
    /// # Errors
    ///
    /// Returns [`Decline`] if either operand is not packed under block scales, if decoding `lhs`
    /// fails, or if the underlying packed routine declines the decoded tensors.
    pub fn launch_activation_decoded(
        &self,
        tensors: &MatmulTensors,
        dequantizer: &dyn TensorDequantizer,
    ) -> Result<(), Decline> {
        if !matches!(tensors.lhs().read(), StoredRead::Blocks(_))
            || !matches!(tensors.rhs().read(), StoredRead::Blocks(_))
        {
            return Err(ACTIVATION_DECODE_UNNECESSARY);
        }
        self.group.admits(true)?;
        let out_elem = tensors.out().elem();
        let decoded_lhs = decode_operand(
            &self.hw,
            tensors.client(),
            tensors.lhs(),
            out_elem,
            MatmulOperand::Lhs,
            dequantizer,
        )?;
        let rows_kind = MatmulSettingLauncher::rows_kind(self.settings);
        let decoded_tensors = tensors.with_lhs(StoredTensor::plain(decoded_lhs), rows_kind)?;
        MatmulSettingLauncher::launch(&self.hw, &decoded_tensors, self.settings)
    }
}

impl MatmulCandidate {
    /// Whether this candidate measures `prepared` on a product that is `packed` or float: a
    /// packed one always, a float one within [`SMALL_CUBE_PLANES`].
    fn measures(&self, packed: bool, prepared: &MatmulPrepared) -> bool {
        packed || measured_on(&self.hw, prepared)
    }

    fn list_few_rows(hw: &Hardware) -> Vec<Self> {
        let mut float = Vec::new();
        float.extend(
            PlaneShuffleMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            CubeShuffleMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            UnitWholeKMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            UnitRegistersMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );

        let mut packed = Vec::new();
        packed.extend(
            PlaneShuffleMatmulRoutine::packed_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            CubeShuffleMatmulRoutine::packed_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            CubeStagedMatmulRoutine::packed_one_step_settings()
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        Self::merge_groups(hw, float, packed)
    }

    fn list_many_rows(hw: &Hardware) -> Vec<Self> {
        let mut float = Vec::new();
        float.extend(
            CubeStagedMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            CubeStagedFillerMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            CubeStagedTmaStoredMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            CubeStagedWgmmaMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            HypercubeLastArrivalMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        float.extend(
            UnitRegistersMatmulRoutine::settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );

        let mut packed = Vec::new();
        packed.extend(
            CubeStagedMatmulRoutine::packed_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            CubeStagedFillerMatmulRoutine::packed_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            HypercubeLastArrivalMatmulRoutine::packed_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        Self::merge_groups(hw, float, packed)
    }

    fn list_block_scaled(hw: &Hardware) -> Vec<Self> {
        let mut packed = Vec::new();
        packed.extend(
            CubeStagedMatmulRoutine::block_scaled_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            CubeStagedTmaStoredMatmulRoutine::block_scaled_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        packed.extend(
            HypercubeLastArrivalMatmulRoutine::block_scaled_settings(hw)
                .into_iter()
                .map(MatmulRoutineSettings::from),
        );
        Self::merge_groups(hw, Vec::new(), packed)
    }

    fn list_few_rows_block_scaled(hw: &Hardware) -> Vec<Self> {
        let mut candidates = Self::list_few_rows(hw);
        for candidate in Self::list_block_scaled(hw) {
            if !candidates.iter().any(|c| c.settings == candidate.settings) {
                candidates.push(candidate);
            }
        }
        candidates
    }

    fn merge_groups(
        hw: &Hardware,
        float: Vec<MatmulRoutineSettings>,
        packed: Vec<MatmulRoutineSettings>,
    ) -> Vec<Self> {
        let mut out: Vec<Self> = Vec::new();
        for settings in float {
            let group = match packed.contains(&settings) {
                true => CandidateGroup::Either,
                false => CandidateGroup::Float,
            };
            if !out.iter().any(|c| c.settings == settings) {
                out.push(Self {
                    hw: hw.clone(),
                    settings,
                    group,
                });
            }
        }
        for settings in packed {
            if !out.iter().any(|c| c.settings == settings) {
                out.push(Self {
                    hw: hw.clone(),
                    settings,
                    group: CandidateGroup::Packed,
                });
            }
        }
        out
    }
}

#[cfg(test)]
mod cap_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::elements::MatmulElements;
    use crate::kernels::{
        MatmulBatching, MatmulReading, OperandKey, OperandKind, OperandLayout, StartAlignment,
    };
    use cubecl::features::MmaConfig;
    use cubecl::ir::{ElemType, FloatKind};
    use cubek_microkernel::matmul::MatmulDestination;
    use cubek_std::devices;
    use cubek_std::layout::ColumnRoles;
    use cubek_std::matmul_dimensions::{K, N};
    use cubek_std::tune_key::LineAlignment;

    const F16: ElemType = ElemType::Float(FloatKind::F16);
    const F32: ElemType = ElemType::Float(FloatKind::F32);

    pub(super) fn offering_f16(hw: Hardware) -> Hardware {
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

    #[test]
    fn candidates_list_and_deduplicate_without_repeating_settings() {
        let hw = offering_f16(devices::strix_halo());
        let list = MatmulCandidate::list(&hw);
        assert!(!list.is_empty());
        for (i, candidate) in list.iter().enumerate() {
            assert!(
                !list[..i]
                    .iter()
                    .any(|other| other.settings() == candidate.settings()),
                "duplicate candidate setting: {}",
                candidate.name()
            );
        }
    }

    /// A float `f16` product of `m` by `k` and `k` by `n`, both row-major.
    pub(super) fn float_key(m: usize, n: usize, k: usize) -> MatmulKey {
        MatmulKey {
            elements: MatmulElements::uniform(F16),
            m_count: m,
            n_count: n,
            k_count: k,
            batch_count: 1,
            lhs: OperandKey {
                kind: OperandKind::Float,
                layout: OperandLayout::Along(K),
                batching: MatmulBatching::Shared,
                roles: ColumnRoles::Single,
                line_alignment: LineAlignment::MAX,
                start_alignment: StartAlignment::MAX,
            },
            rhs: OperandKey {
                kind: OperandKind::Float,
                layout: OperandLayout::Along(N),
                batching: MatmulBatching::Shared,
                roles: ColumnRoles::Single,
                line_alignment: LineAlignment::MAX,
                start_alignment: StartAlignment::MAX,
            },
            out_layout: OperandLayout::Along(N),
            out_alignment: LineAlignment::MAX,
            out_start_alignment: StartAlignment::MAX,
            destination: MatmulDestination::Buffer,
            reading: MatmulReading::AsStored,
            has_workspace: false,
            index: None,
        }
    }

    /// The floor prepares on every device, including those whose measured cubes are held
    /// ([`SMALL_CUBE_PLANES`]): planes wider than 32 lanes, and a GPU of few compute units.
    #[test]
    fn unit_registers_floor_prepares_on_every_device() {
        let key = float_key(256, 256, 256);
        let mut few_workers = offering_f16(devices::strix_halo());
        devices::topology(&mut few_workers).num_streaming_multiprocessors = Some(10);
        for hw in [
            offering_f16(devices::rdna_range()),
            offering_f16(devices::cdna_wave64()),
            few_workers,
            devices::wgpu_no_subgroups(),
            devices::cpu_12(),
        ] {
            let floor = MatmulCandidate::from_settings(
                hw,
                MatmulRoutineSettings::UnitRegisters(
                    crate::kernels::UnitRegistersMatmulRoutineSettings::DEFAULT,
                ),
                CandidateGroup::Float,
            );
            let prepared = floor.prepare(&key).expect("unit floor prepares everywhere");
            assert!(prepared.cube_block().m_count > 0);
            assert!(prepared.cube_block().n_count > 0);
            assert!(prepared.cube_block().k_count > 0);
        }
    }
}
