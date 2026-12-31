//! Cipher type enum and static, exhaustive dispatch to the solvers.
//!
//! Routing uses an enum and an exhaustive `match`; there is no trait object
//! (`Box<dyn Solver>`) and no wildcard arm. Adding a new [`CipherType`] variant
//! makes the compiler reject every incomplete match site.

use serde::Serialize;

use crate::error::{Error, Result};
use crate::solvers::{self, SolveContext, SolveResult};

/// Monoalphabetic cipher variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum MonoVariant {
    Caesar,
    Affine,
    Substitution,
}

impl MonoVariant {
    pub fn name(self) -> &'static str {
        match self {
            MonoVariant::Caesar => "Caesar",
            MonoVariant::Affine => "Affine",
            MonoVariant::Substitution => "Substitution",
        }
    }
}

/// Transposition / digraph cipher variants handled by the transposition module.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize)]
pub enum TranspoVariant {
    RailFence,
    Columnar,
    Playfair,
}

impl TranspoVariant {
    pub fn name(self) -> &'static str {
        match self {
            TranspoVariant::RailFence => "Rail Fence",
            TranspoVariant::Columnar => "Columnar Transposition",
            TranspoVariant::Playfair => "Playfair",
        }
    }
}

/// Classical cipher types supported by the cracker.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize)]
pub enum CipherType {
    Monoalphabetic { variant: MonoVariant },
    Polyalphabetic { key_length_hint: Option<usize> },
    Transposition { variant: TranspoVariant },
    Hill,
    Xor,
    /// Composite cipher. `inner` is the **outermost** layer to peel first;
    /// further layers are discovered by fingerprinting each intermediate result.
    Composite { inner: Box<CipherType> },
}

impl CipherType {
    /// Human-readable name (exhaustive match, no wildcard).
    pub fn describe(&self) -> String {
        match self {
            CipherType::Monoalphabetic { variant } => {
                format!("Monoalphabetic/{}", variant.name())
            }
            CipherType::Polyalphabetic { key_length_hint } => match key_length_hint {
                Some(k) => format!("Polyalphabetic (key length hint {k})"),
                None => "Polyalphabetic".to_string(),
            },
            CipherType::Transposition { variant } => {
                format!("Transposition/{}", variant.name())
            }
            CipherType::Hill => "Hill".to_string(),
            CipherType::Xor => "Single-byte XOR".to_string(),
            CipherType::Composite { inner } => format!("Composite({})", inner.describe()),
        }
    }

    /// Short name used in compact reports.
    pub fn short_name(&self) -> String {
        match self {
            CipherType::Monoalphabetic { variant } => variant.name().to_string(),
            CipherType::Polyalphabetic { key_length_hint } => match key_length_hint {
                Some(k) => format!("Vigenere({k})"),
                None => "Vigenere".to_string(),
            },
            CipherType::Transposition { variant } => variant.name().to_string(),
            CipherType::Hill => "Hill".to_string(),
            CipherType::Xor => "XOR".to_string(),
            CipherType::Composite { inner } => format!("Composite[{}]", inner.short_name()),
        }
    }

    /// True when both cipher types target the same cipher family/variant
    /// (used to deduplicate fallback candidate lists).
    pub fn same_family(&self, other: &CipherType) -> bool {
        match self {
            CipherType::Monoalphabetic { variant: a } => {
                matches!(other, CipherType::Monoalphabetic { variant: b } if a == b)
            }
            CipherType::Polyalphabetic { .. } => {
                matches!(other, CipherType::Polyalphabetic { .. })
            }
            CipherType::Transposition { variant: a } => {
                matches!(other, CipherType::Transposition { variant: b } if a == b)
            }
            CipherType::Hill => matches!(other, CipherType::Hill),
            CipherType::Xor => matches!(other, CipherType::Xor),
            CipherType::Composite { inner: a } => match other {
                CipherType::Composite { inner: b } => a.same_family(b),
                CipherType::Monoalphabetic { .. }
                | CipherType::Polyalphabetic { .. }
                | CipherType::Transposition { .. }
                | CipherType::Hill
                | CipherType::Xor => false,
            },
        }
    }
}

/// Route a cipher type to its solver using enum + exhaustive match.
///
/// `max_depth` bounds composite peeling; non-composite variants ignore it.
pub fn solve(
    ciphertext: &str,
    cipher_type: &CipherType,
    ctx: &SolveContext<'_>,
    max_depth: u8,
) -> Result<SolveResult> {
    match cipher_type {
        CipherType::Monoalphabetic { variant } => {
            solvers::monoalphabetic::solve(ciphertext, *variant, ctx)
        }
        CipherType::Polyalphabetic { key_length_hint } => {
            solvers::polyalphabetic::solve(ciphertext, *key_length_hint, ctx)
        }
        CipherType::Transposition { variant } => {
            solvers::transposition::solve(ciphertext, *variant, ctx)
        }
        CipherType::Hill => solvers::hill::solve(ciphertext, ctx),
        CipherType::Xor => solvers::xor::solve(ciphertext, ctx),
        CipherType::Composite { inner } => {
            if max_depth == 0 {
                return Err(Error::DepthExceeded);
            }
            solvers::composite::solve(ciphertext, inner, ctx, max_depth)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Config;
    use crate::scoring::ngram_table::table;
    use crate::scoring::AdaptiveScorer;

    #[test]
    fn every_variant_routes_to_the_right_solver() {
        // Each call must reach its module solver and produce a SolveResult
        // (no DepthExceeded / Model errors for non-composite variants).
        let t = table(4).unwrap();
        let scorer = AdaptiveScorer::new(t, false);
        let config = Config::default();
        let ctx = SolveContext {
            scorer: &scorer,
            nlm: None,
            classifier: None,
            config: &config,
            deadline: None,
        };
        let text = "WKH TXLFN EURZQ IRA MXPSV RYHU WKH ODCB GRJ";
        let types = [
            CipherType::Monoalphabetic { variant: MonoVariant::Caesar },
            CipherType::Monoalphabetic { variant: MonoVariant::Affine },
            CipherType::Polyalphabetic { key_length_hint: None },
            CipherType::Transposition { variant: TranspoVariant::RailFence },
            CipherType::Polyalphabetic { key_length_hint: Some(5) },
        ];
        for ct in &types {
            let res = solve(text, ct, &ctx, 3);
            assert!(res.is_ok(), "routing failed for {ct:?}: {res:?}");
        }
        assert!(matches!(
            solve(text, &CipherType::Hill, &ctx, 3),
            Ok(_)
        ));
        assert!(matches!(solve(text, &CipherType::Xor, &ctx, 3), Ok(_)));
        assert!(matches!(
            solve(
                text,
                &CipherType::Transposition { variant: TranspoVariant::Columnar },
                &ctx,
                3
            ),
            Ok(_)
        ));
        assert!(matches!(
            solve(
                text,
                &CipherType::Transposition { variant: TranspoVariant::Playfair },
                &ctx,
                3
            ),
            Ok(_)
        ));
        // Composite with zero depth must be refused.
        let composite = CipherType::Composite {
            inner: Box::new(CipherType::Monoalphabetic { variant: MonoVariant::Caesar }),
        };
        assert!(matches!(
            solve(text, &composite, &ctx, 0),
            Err(Error::DepthExceeded)
        ));
    }

    #[test]
    fn cipher_type_family_helpers() {
        let a = CipherType::Monoalphabetic { variant: MonoVariant::Caesar };
        let b = CipherType::Monoalphabetic { variant: MonoVariant::Affine };
        assert!(!a.same_family(&b));
        assert_eq!(a.short_name(), "Caesar");
        assert!(CipherType::Hill.same_family(&CipherType::Hill));
    }
}
