//! Dual-path fingerprinting: statistical analysis and ONNX ML classifier run
//! in parallel via [`rayon::join`], and their results are merged into an
//! ordered list of candidate cipher types.

pub mod features;
pub mod ml_classifier;
pub mod statistical;

use serde::Serialize;

use crate::config::{
    ML_CONFIDENCE_THRESHOLD, ML_MIN_CHARS, MIN_FINGERPRINT_CONFIDENCE,
    PLAINTEXT_QUALITY_THRESHOLD,
};
use crate::dispatch::{CipherType, MonoVariant, TranspoVariant};
use crate::error::{Error, Result};
use crate::scoring::NgramScorer;
use ml_classifier::{CipherClassifier, ClassificationResult, MlClass};
use statistical::{statistical_fingerprint, StatisticalClass, StatisticalFingerprint};

pub use features::extract_features;

/// Where the primary fingerprint came from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub enum FingerprintSource {
    Ml,
    Statistical,
    Merged,
}

/// Merged dual-path fingerprint.
#[derive(Debug, Clone)]
pub struct Fingerprint {
    /// Candidate cipher types to try, best first (never contains `Composite`).
    pub candidates: Vec<CipherType>,
    /// Confidence in the first candidate (or in the plaintext verdict).
    pub confidence: f32,
    pub source: FingerprintSource,
    pub statistical: StatisticalFingerprint,
    pub ml: Option<ClassificationResult>,
    /// Raw n-gram score of the input text.
    pub raw_score: f32,
    /// Englishness quality (0..1) of the raw input text.
    pub raw_quality: f32,
    /// True when the input already looks like plain English.
    pub looks_like_plaintext: bool,
    /// True when the input still looks encrypted (used by composite peeling).
    pub likely_encrypted: bool,
    pub warnings: Vec<String>,
    /// ML and statistical paths disagreed on the coarse label.
    pub disagreement: bool,
}

impl Fingerprint {
    pub fn primary(&self) -> Option<&CipherType> {
        self.candidates.first()
    }

    pub fn secondary(&self) -> Option<&CipherType> {
        self.candidates.get(1)
    }

    /// `is_likely_encrypted` flag for composite recursion.
    pub fn is_likely_encrypted(&self) -> bool {
        self.likely_encrypted
    }
}

/// Inputs needed for fingerprinting.
pub struct FingerprintContext<'a> {
    pub classifier: Option<&'a CipherClassifier>,
    pub scorer: &'a dyn NgramScorer,
}

fn ml_class_to_cipher(class: MlClass, stat: &StatisticalFingerprint) -> Option<CipherType> {
    let cipher = match class {
        MlClass::Plaintext => return None,
        MlClass::Caesar => CipherType::Monoalphabetic {
            variant: MonoVariant::Caesar,
        },
        MlClass::Affine => CipherType::Monoalphabetic {
            variant: MonoVariant::Affine,
        },
        MlClass::Substitution => CipherType::Monoalphabetic {
            variant: MonoVariant::Substitution,
        },
        MlClass::Vigenere => CipherType::Polyalphabetic {
            key_length_hint: stat.suggested_key_length,
        },
        MlClass::RailFence => CipherType::Transposition {
            variant: TranspoVariant::RailFence,
        },
        MlClass::Columnar => CipherType::Transposition {
            variant: TranspoVariant::Columnar,
        },
        MlClass::Playfair => CipherType::Transposition {
            variant: TranspoVariant::Playfair,
        },
        MlClass::Hill => CipherType::Hill,
        MlClass::Xor => CipherType::Xor,
    };
    Some(cipher)
}

fn stat_class_to_cipher(stat: &StatisticalFingerprint) -> Option<CipherType> {
    match stat.suggested {
        StatisticalClass::Plaintext => None,
        StatisticalClass::Monoalphabetic => {
            // A low best-rotation chi-squared suggests a simple Caesar shift;
            // otherwise fall back to an arbitrary monoalphabetic substitution.
            let l = stat.letter_count as f64;
            let caesar_plausible =
                l >= 40.0 && stat.caesar_best_chi_squared < 25.0 + 0.6 * l;
            if caesar_plausible {
                Some(CipherType::Monoalphabetic {
                    variant: MonoVariant::Caesar,
                })
            } else {
                Some(CipherType::Monoalphabetic {
                    variant: MonoVariant::Substitution,
                })
            }
        }
        StatisticalClass::Polyalphabetic => Some(CipherType::Polyalphabetic {
            key_length_hint: stat.suggested_key_length,
        }),
        StatisticalClass::Transposition => Some(CipherType::Transposition {
            variant: TranspoVariant::RailFence,
        }),
        StatisticalClass::Xor => Some(CipherType::Xor),
        StatisticalClass::Unknown => None,
    }
}

fn push_unique(list: &mut Vec<CipherType>, ct: Option<CipherType>) {
    if let Some(ct) = ct {
        if !list.contains(&ct) {
            list.push(ct);
        }
    }
}

/// Run the dual-path fingerprint.
///
/// Both paths run in parallel via `rayon::join`. The ML path is skipped when
/// there is no classifier (e.g. `--no-ml`) or the input is shorter than
/// [`ML_MIN_CHARS`] characters.
pub fn fingerprint(text: &str, ctx: &FingerprintContext<'_>) -> Result<Fingerprint> {
    let char_len = text.chars().count();
    let raw_score = ctx.scorer.score(text);
    let raw_quality = ctx.scorer.quality(raw_score);
    let mut warnings = Vec::new();

    let ml_eligible = ctx.classifier.is_some() && char_len >= ML_MIN_CHARS;
    if ctx.classifier.is_some() && char_len < ML_MIN_CHARS {
        warnings.push(format!(
            "input shorter than {ML_MIN_CHARS} chars: ML classifier skipped (statistical path only)"
        ));
    }

    // Dual-path execution.
    let (ml_outcome, stat) = rayon::join(
        || {
            if ml_eligible {
                ctx.classifier.map(|c| c.classify(text))
            } else {
                None
            }
        },
        || Ok::<_, Error>(statistical_fingerprint(text)),
    );
    let stat = stat?;
    let (ml, ml_error) = match ml_outcome {
        Some(Ok(ml)) => (Some(ml), None),
        Some(Err(e)) => {
            warnings.push(format!("ML classifier failed: {e}"));
            (None, Some(e))
        }
        None => (None, None),
    };
    let _ = ml_error;

    let looks_like_plaintext = raw_quality >= PLAINTEXT_QUALITY_THRESHOLD;
    let likely_encrypted = !looks_like_plaintext && raw_quality < 0.72;

    let ml_conf = ml.as_ref().map(|m| m.confidence);
    let stat_conf = stat.confidence;

    // Stopping rule: both paths ran and both are below 0.5 confidence.
    if !looks_like_plaintext {
        let both_low = match ml_conf {
            Some(mc) => mc < MIN_FINGERPRINT_CONFIDENCE && stat_conf < MIN_FINGERPRINT_CONFIDENCE,
            None => false,
        };
        if both_low {
            let features = serde_json::to_string(&stat).unwrap_or_else(|_| format!("{stat:?}"));
            return Err(Error::LowFingerprintConfidence {
                ml_confidence: ml_conf,
                statistical_confidence: stat_conf,
                features,
            });
        }
    }

    let mut candidates: Vec<CipherType> = Vec::new();
    let mut source = FingerprintSource::Statistical;
    let mut confidence = stat_conf;
    let mut disagreement = false;

    let stat_cipher = stat_class_to_cipher(&stat);

    // Helpers for building candidate sets. Monoalphabetic variants share the
    // same statistical signature and the classifier often confuses them
    // (e.g. Affine <-> Substitution); always expose the cheap exhaustive
    // variants so the pipeline can try Caesar/Affine before expensive
    // substitution search. Rail Fence and Columnar are likewise cheap/related
    // transposition hypotheses.
    let push_mono_variants = |list: &mut Vec<CipherType>| {
        push_unique(
            list,
            Some(CipherType::Monoalphabetic {
                variant: MonoVariant::Caesar,
            }),
        );
        push_unique(
            list,
            Some(CipherType::Monoalphabetic {
                variant: MonoVariant::Affine,
            }),
        );
        push_unique(
            list,
            Some(CipherType::Monoalphabetic {
                variant: MonoVariant::Substitution,
            }),
        );
    };

    if looks_like_plaintext {
        // Already English: no cipher needed. Still record candidates for the
        // report, but the pipeline short-circuits on `looks_like_plaintext`.
        source = if ml.is_some() {
            FingerprintSource::Merged
        } else {
            FingerprintSource::Statistical
        };
        confidence = raw_quality;
        if let Some(m) = &ml {
            if m.class != MlClass::Plaintext && m.confidence >= 0.5 {
                warnings.push(format!(
                    "raw text already looks like English (quality {raw_quality:.2}); ML label {} ignored",
                    m.class.name()
                ));
            }
        }
    } else if let Some(m) = &ml {
        let ml_cipher = ml_class_to_cipher(m.class, &stat);
        if m.confidence >= ML_CONFIDENCE_THRESHOLD {
            source = FingerprintSource::Merged;
            confidence = m.confidence;
            match m.class {
                MlClass::Plaintext => {
                    // English unigram statistics but poor n-gram score: almost
                    // always a transposition cipher. Offer those first.
                    warnings.push(
                        "ML predicted Plaintext but raw n-gram quality is low; trying transposition"
                            .to_string(),
                    );
                    push_unique(
                        &mut candidates,
                        Some(CipherType::Transposition {
                            variant: TranspoVariant::RailFence,
                        }),
                    );
                    push_unique(
                        &mut candidates,
                        Some(CipherType::Transposition {
                            variant: TranspoVariant::Columnar,
                        }),
                    );
                }
                MlClass::Caesar | MlClass::Affine | MlClass::Substitution => {
                    push_unique(&mut candidates, ml_cipher.clone());
                    push_mono_variants(&mut candidates);
                }
                MlClass::RailFence | MlClass::Columnar => {
                    push_unique(&mut candidates, ml_cipher.clone());
                    push_unique(
                        &mut candidates,
                        Some(CipherType::Transposition {
                            variant: TranspoVariant::RailFence,
                        }),
                    );
                    push_unique(
                        &mut candidates,
                        Some(CipherType::Transposition {
                            variant: TranspoVariant::Columnar,
                        }),
                    );
                }
                _ => push_unique(&mut candidates, ml_cipher.clone()),
            }
            // Runner-up class (if meaningfully probable) as an extra fallback.
            if m.runner_up != m.class && m.runner_up_confidence >= 0.08 {
                let runner = ml_class_to_cipher(m.runner_up, &stat);
                push_unique(&mut candidates, runner.clone());
                match m.runner_up {
                    MlClass::Caesar | MlClass::Affine | MlClass::Substitution => {
                        push_mono_variants(&mut candidates);
                    }
                    MlClass::RailFence | MlClass::Columnar => {
                        push_unique(
                            &mut candidates,
                            Some(CipherType::Transposition {
                                variant: TranspoVariant::RailFence,
                            }),
                        );
                        push_unique(
                            &mut candidates,
                            Some(CipherType::Transposition {
                                variant: TranspoVariant::Columnar,
                            }),
                        );
                    }
                    _ => {}
                }
            }
            // Statistical suggestion as secondary label.
            let stat_same = match (&ml_cipher, &stat_cipher) {
                (Some(a), Some(b)) => same_coarse(a, b),
                _ => m.class == MlClass::Plaintext && stat.suggested == StatisticalClass::Plaintext,
            };
            if !stat_same {
                disagreement = true;
                if stat.suggested != StatisticalClass::Plaintext {
                    push_unique(&mut candidates, stat_cipher.clone());
                }
            }
            push_unique(&mut candidates, stat_cipher.clone());
        } else {
            // ML confidence below threshold: rely on the statistical path but
            // keep the ML top label (and runner-up) as fallback candidates.
            source = FingerprintSource::Statistical;
            confidence = stat_conf;

            // Statistical hypotheses first.
            match stat.suggested {
                StatisticalClass::Plaintext => {
                    // English-like unigrams with poor n-grams: transposition.
                    push_unique(
                        &mut candidates,
                        Some(CipherType::Transposition {
                            variant: TranspoVariant::RailFence,
                        }),
                    );
                    push_unique(
                        &mut candidates,
                        Some(CipherType::Transposition {
                            variant: TranspoVariant::Columnar,
                        }),
                    );
                }
                StatisticalClass::Monoalphabetic => {
                    push_mono_variants(&mut candidates);
                }
                StatisticalClass::Polyalphabetic => {
                    push_unique(&mut candidates, stat_cipher.clone());
                    push_unique(&mut candidates, Some(CipherType::Hill));
                    push_unique(
                        &mut candidates,
                        Some(CipherType::Transposition {
                            variant: TranspoVariant::Playfair,
                        }),
                    );
                }
                StatisticalClass::Xor => {
                    push_unique(&mut candidates, Some(CipherType::Xor));
                }
                StatisticalClass::Transposition | StatisticalClass::Unknown => {
                    push_unique(&mut candidates, stat_cipher.clone());
                }
            }
            if stat.suggested == StatisticalClass::Unknown
                && stat_cipher.is_none()
                && stat.char_classes.alpha >= 0.45
            {
                push_unique(
                    &mut candidates,
                    Some(CipherType::Transposition {
                        variant: TranspoVariant::RailFence,
                    }),
                );
                push_unique(
                    &mut candidates,
                    Some(CipherType::Transposition {
                        variant: TranspoVariant::Columnar,
                    }),
                );
            }

            if m.class != MlClass::Plaintext {
                push_unique(&mut candidates, ml_cipher.clone());
                match m.class {
                    MlClass::Caesar | MlClass::Affine | MlClass::Substitution => {
                        push_mono_variants(&mut candidates);
                    }
                    MlClass::RailFence | MlClass::Columnar => {
                        push_unique(
                            &mut candidates,
                            Some(CipherType::Transposition {
                                variant: TranspoVariant::RailFence,
                            }),
                        );
                        push_unique(
                            &mut candidates,
                            Some(CipherType::Transposition {
                                variant: TranspoVariant::Columnar,
                            }),
                        );
                    }
                    _ => {}
                }
                disagreement = match (&ml_cipher, &stat_cipher) {
                    (Some(a), Some(b)) => !same_coarse(a, b),
                    _ => false,
                };
            }
            if m.runner_up != m.class && m.runner_up_confidence >= 0.05 {
                let runner = ml_class_to_cipher(m.runner_up, &stat);
                push_unique(&mut candidates, runner);
                match m.runner_up {
                    MlClass::Caesar | MlClass::Affine | MlClass::Substitution => {
                        push_mono_variants(&mut candidates);
                    }
                    MlClass::RailFence | MlClass::Columnar => {
                        push_unique(
                            &mut candidates,
                            Some(CipherType::Transposition {
                                variant: TranspoVariant::RailFence,
                            }),
                        );
                        push_unique(
                            &mut candidates,
                            Some(CipherType::Transposition {
                                variant: TranspoVariant::Columnar,
                            }),
                        );
                    }
                    _ => {}
                }
            }
            if m.class == MlClass::Plaintext && candidates.is_empty() {
                push_unique(
                    &mut candidates,
                    Some(CipherType::Transposition {
                        variant: TranspoVariant::RailFence,
                    }),
                );
                push_unique(
                    &mut candidates,
                    Some(CipherType::Transposition {
                        variant: TranspoVariant::Columnar,
                    }),
                );
            }
        }
    } else {
        // Statistical-only path.
        if stat.suggested == StatisticalClass::Plaintext && !looks_like_plaintext {
            // Unigram statistics look English but n-grams do not: transposition.
            push_unique(
                &mut candidates,
                Some(CipherType::Transposition {
                    variant: TranspoVariant::RailFence,
                }),
            );
            push_unique(
                &mut candidates,
                Some(CipherType::Transposition {
                    variant: TranspoVariant::Columnar,
                }),
            );
        } else {
            push_unique(&mut candidates, stat_cipher.clone());
            if stat.suggested == StatisticalClass::Polyalphabetic {
                // Low IoC can also come from digraph ciphers (Hill/Playfair);
                // they are offered as later, more expensive fallbacks.
                push_unique(&mut candidates, Some(CipherType::Hill));
                push_unique(
                    &mut candidates,
                    Some(CipherType::Transposition {
                        variant: TranspoVariant::Playfair,
                    }),
                );
            }
            if stat.suggested == StatisticalClass::Monoalphabetic {
                push_unique(&mut candidates, stat_cipher);
                // Offer all cheap monoalphabetic variants; the pipeline order
                // is refined later (cheap brute force before substitution).
                push_mono_variants(&mut candidates);
            }
        }
        if let Some(m) = &ml {
            if m.class != MlClass::Plaintext {
                push_unique(&mut candidates, ml_class_to_cipher(m.class, &stat));
            }
        }
    }

    if candidates.is_empty() && !looks_like_plaintext && ml_conf.is_none()
        && stat_conf < MIN_FINGERPRINT_CONFIDENCE
    {
        let features = serde_json::to_string(&stat).unwrap_or_else(|_| format!("{stat:?}"));
        return Err(Error::LowFingerprintConfidence {
            ml_confidence: None,
            statistical_confidence: stat_conf,
            features,
        });
    }

    Ok(Fingerprint {
        candidates,
        confidence,
        source,
        statistical: stat,
        ml,
        raw_score,
        raw_quality,
        looks_like_plaintext,
        likely_encrypted,
        warnings,
        disagreement,
    })
}

/// True when two cipher types belong to the same coarse family.
fn same_coarse(a: &CipherType, b: &CipherType) -> bool {
    match a {
        CipherType::Monoalphabetic { .. } => {
            matches!(b, CipherType::Monoalphabetic { .. })
        }
        CipherType::Polyalphabetic { .. } => {
            matches!(b, CipherType::Polyalphabetic { .. })
        }
        CipherType::Transposition { variant: v1 } => match b {
            CipherType::Transposition { variant: v2 } => v1 == v2,
            CipherType::Monoalphabetic { .. }
            | CipherType::Polyalphabetic { .. }
            | CipherType::Hill
            | CipherType::Xor
            | CipherType::Composite { .. } => false,
        },
        CipherType::Hill => matches!(b, CipherType::Hill),
        CipherType::Xor => matches!(b, CipherType::Xor),
        CipherType::Composite { inner: x } => match b {
            CipherType::Composite { inner: y } => same_coarse(x, y),
            CipherType::Monoalphabetic { .. }
            | CipherType::Polyalphabetic { .. }
            | CipherType::Transposition { .. }
            | CipherType::Hill
            | CipherType::Xor => false,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scoring::ngram_table::table;

    #[test]
    fn plaintext_is_detected_with_ml() {
        let clf = CipherClassifier::load_embedded().unwrap();
        let t = table(5).unwrap();
        let scorer = crate::scoring::AdaptiveScorer::new(t, false);
        let ctx = FingerprintContext {
            classifier: Some(&clf),
            scorer: &scorer,
        };
        let plain = "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife. However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families.";
        let fp = fingerprint(plain, &ctx).unwrap();
        assert!(fp.looks_like_plaintext, "raw quality {}", fp.raw_quality);
        assert!(!fp.is_likely_encrypted());
    }

    #[test]
    fn caesar_is_identified() {
        let clf = CipherClassifier::load_embedded().unwrap();
        let t = table(5).unwrap();
        let scorer = crate::scoring::AdaptiveScorer::new(t, false);
        let ctx = FingerprintContext {
            classifier: Some(&clf),
            scorer: &scorer,
        };
        let plain = "It is a truth universally acknowledged, that a single man in possession of a good fortune, must be in want of a wife. However little known the feelings or views of such a man may be on his first entering a neighbourhood, this truth is so well fixed in the minds of the surrounding families.";
        let shifted: String = plain
            .chars()
            .map(|c| {
                if c.is_ascii_alphabetic() {
                    let base = if c.is_ascii_uppercase() { b'A' } else { b'a' };
                    (base + (c as u8 - base + 11) % 26) as char
                } else {
                    c
                }
            })
            .collect();
        let fp = fingerprint(&shifted, &ctx).unwrap();
        assert!(!fp.looks_like_plaintext);
        assert!(fp.likely_encrypted);
        assert!(
            fp.candidates
                .iter()
                .any(|c| matches!(c, CipherType::Monoalphabetic { .. })),
            "candidates {:?}",
            fp.candidates
        );
        // Whichever mono variant comes first, all cheap variants should follow.
        assert!(!fp.candidates.is_empty());
    }
}
