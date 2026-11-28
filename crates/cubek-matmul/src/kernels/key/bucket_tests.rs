//! How a float product's `k` and `n` key ([`MatmulTuneKey::bucketed`]).

use super::*;
use cubecl::ir::FloatKind;
use cubecl::quant::scheme::{QuantScheme, QuantStore, QuantValue, ScaleDtype};

const F16: ElemType = ElemType::Float(FloatKind::F16);

/// A float product's `k` and `n` key by the power of two above them where whole vector lines
/// divide them, and exactly where none does; a packed product's always exactly.
#[test]
fn a_float_products_k_and_n_bucket_where_whole_lines_divide_them() {
    assert_eq!(MatmulTuneKey::bucketed(3968), 4096);
    assert_eq!(MatmulTuneKey::bucketed(4288), 8192);
    assert_eq!(MatmulTuneKey::bucketed(4096), 4096);
    assert_eq!(MatmulTuneKey::bucketed(96), 128);
    assert_eq!(MatmulTuneKey::bucketed(25088), 8192);
    assert_eq!(MatmulTuneKey::bucketed(257), 257);
    assert_eq!(MatmulTuneKey::bucketed(1028), 1028);
    assert_eq!(MatmulTuneKey::bucketed(300), 300);

    let extents = |key: MatmulTuneKey| (key.shape().k, key.shape().n);
    let (m, k, n) = (64, 3968, 1088);
    let lhs = Metadata::new([m, k], vec![k, 1]);
    let rhs = Metadata::new([k, n], vec![n, 1]);
    let float = create_key(F16, (&lhs, OperandKind::Float), (&rhs, OperandKind::Float));
    assert_eq!(extents(float), (4096, 2048));

    let q4 = QuantScheme::default()
        .with_value(QuantValue::Q4S)
        .per_block(vec![32, 1], ScaleDtype::F16)
        .with_store(QuantStore::PackedU32(1));
    let packed = Metadata::new([k, n], vec![1, k / 8]);
    let packed = create_key(
        F16,
        (&lhs, OperandKind::Float),
        (&packed, OperandKind::Quantized(q4)),
    );
    assert_eq!(extents(packed), (k, n));
}
