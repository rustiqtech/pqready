//! What a function's state says of its values, asked and told in one place (`Fact`): whether the
//! domains together entail a fact (`entails`), and what an edge out of a comparison tells them
//! (`of_comparison`), each fact then taken in by the state (`State::assume`, in `interpret`).
//!
//! The domains are the evidence: each over-approximates every execution reaching a point, so what
//! they entail holds of all of them. A fact is asked of whichever domain can answer it: a
//! difference of affine forms of the zone (`zone::Zone`), an equality of the constants and
//! identities, a range read unsigned of the numbers a value may be (`wrapped::Wrapped`). Reasoning
//! that needs more than one of them belongs here.

use crate::{
    domain::{
        symbolic::{Affine, Var},
        value::{Value, names_one},
        zone::Zone,
    },
    sbpf::registers::Reg,
};

/// Something a state may say of its values.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Fact {
    /// `a − b ≤ k`, read signed, for numbers or addresses from one base.
    LessEq { a: Affine, b: Affine, k: i64 },
    /// `a` and `b` are equal; `holding`, the registers they are in.
    Equal {
        a: Value,
        b: Value,
        holding: Vec<Reg>,
    },
    /// `value`, in registers `holding`, is from `lo` up to `hi`, read unsigned (`lo ≤ hi`).
    Within {
        value: Value,
        holding: Vec<Reg>,
        lo: u64,
        hi: u64,
    },
}

impl Fact {
    /// `a − b ≤ k`.
    pub(crate) const fn less_eq(a: Affine, b: Affine, k: i64) -> Fact {
        Fact::LessEq { a, b, k }
    }
}

/// Whether `zone`, with the constants and identities the values carry, entails `fact`: a
/// difference the zone bounds by `k` or less, or of two constants, one no more than `k`; equal
/// values, by one constant each, one identity naming one value, or a zone bounding their
/// difference by zero both ways; numbers all within the range.
pub(crate) fn entails(zone: &Zone, fact: &Fact) -> bool {
    match fact {
        &Fact::LessEq { a, b, k } => {
            let Some((x, y, d)) = Affine::difference(a, b) else {
                return false;
            };
            let Some(c) = k.checked_sub(d) else {
                return false;
            };
            match (x, y) {
                (Var::Zero, Var::Zero) => c >= 0,
                (x, y) => zone.proves(x, y, c),
            }
        }
        Fact::Equal { a, b, .. } => {
            let single = |v: &Value| v.consts.as_ref().filter(|c| c.len() == 1).cloned();
            let constants = single(a).is_some_and(|x| Some(x) == single(b));
            let named = a.ident.is_some_and(names_one) && a.ident == b.ident;
            let bounded = a.affine().zip(b.affine()).is_some_and(|(x, y)| {
                entails(zone, &Fact::less_eq(x, y, 0)) && entails(zone, &Fact::less_eq(y, x, 0))
            });
            constants || named || bounded
        }
        Fact::Within { value, lo, hi, .. } => {
            value.bounds().meet_range(*lo, *hi) == Some(value.bounds())
        }
    }
}

/// How a conditional jump's first operand compares with its second on an edge out of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Comparison {
    Above,
    AtLeast,
    Below,
    AtMost,
    Equal,
}

/// What an edge on which `left` compares with `right` as `comparison` says (`signed`, or read
/// unsigned), `holding` the registers each operand is in (None for an immediate); None where it
/// says something no number can be, so no execution takes the edge.
///
/// - Equal: the operands are, and where one is zero, so are the values the other is zero where
///   (`Value::equal_when_zero`).
/// - Unsigned, with a constant: the other operand's numbers, read unsigned, are on that side of it.
/// - Of affine operands, a bound on their difference: signed, as the comparison has it; unsigned,
///   only under a constant no less than zero, which bounds the other operand from both sides.
pub(crate) fn of_comparison(
    left: &Value,
    right: &Value,
    comparison: Comparison,
    signed: bool,
    holding: [Option<Reg>; 2],
) -> Option<Vec<Fact>> {
    use Comparison::*;
    let mut facts = Vec::new();
    if comparison == Equal {
        let zero = |v: &Value| {
            v.consts
                .as_ref()
                .is_some_and(|c| c.len() == 1 && c.contains(&0))
        };
        facts.push(Fact::Equal {
            a: left.clone(),
            b: right.clone(),
            holding: holding.iter().flatten().copied().collect(),
        });
        for (v, other) in [(left, right), (right, left)] {
            if zero(other) {
                facts.extend(v.equal_when_zero.iter().map(|&(a, b)| Fact::Equal {
                    a: Value::of(a),
                    b: Value::of(b),
                    holding: Vec::new(),
                }));
            }
        }
    }
    if !signed && comparison != Equal {
        let single = |v: &Value| v.consts.as_ref().filter(|c| c.len() == 1)?.first().copied();
        let operands = [
            (holding[0], left, single(right), false),
            (holding[1], right, single(left), true),
        ];
        for (reg, v, constant, flipped) in operands {
            let Some(c) = constant.map(|c| c as u64) else {
                continue;
            };
            // How `v` compares with `c`: as the jump has it, or with the sides swapped.
            let on_v = match (comparison, flipped) {
                (Above, false) | (Below, true) => Above,
                (AtLeast, false) | (AtMost, true) => AtLeast,
                (Below, false) | (Above, true) => Below,
                _ => AtMost,
            };
            let (lo, hi) = match on_v {
                Above => (c.checked_add(1)?, u64::MAX),
                AtLeast => (c, u64::MAX),
                Below => (0, c.checked_sub(1)?),
                _ => (0, c),
            };
            facts.push(Fact::Within {
                value: v.clone(),
                holding: reg.into_iter().collect(),
                lo,
                hi,
            });
        }
    }
    let (Some(a), Some(b)) = (left.affine(), right.affine()) else {
        return Some(facts);
    };
    let less_eq = Fact::less_eq;
    match (comparison, signed) {
        (Equal, _) => facts.extend([less_eq(a, b, 0), less_eq(b, a, 0)]),
        (Above, true) => facts.push(less_eq(b, a, -1)),
        (AtLeast, true) => facts.push(less_eq(b, a, 0)),
        (Below, true) => facts.push(less_eq(a, b, -1)),
        (AtMost, true) => facts.push(less_eq(a, b, 0)),
        (comparison, false) => {
            let constant = |x: Affine| x.constant().is_some_and(|k| k >= 0);
            let (low, high, below) = match comparison {
                Below if constant(b) => (a, b, true),
                AtMost if constant(b) => (a, b, false),
                Above if constant(a) => (b, a, true),
                AtLeast if constant(a) => (b, a, false),
                _ => return Some(facts),
            };
            facts.push(less_eq(low, high, if below { -1 } else { 0 }));
            facts.push(less_eq(Affine::number(0), low, 0));
        }
    }
    Some(facts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        domain::symbolic::Base,
        sbpf::registers::{R1, R2},
    };

    #[test]
    fn a_difference_of_constants_is_entailed_by_any_zone() {
        let zone = Zone::default();
        assert!(entails(
            &zone,
            &Fact::less_eq(Affine::number(3), Affine::number(5), -2)
        ));
        assert!(!entails(
            &zone,
            &Fact::less_eq(Affine::number(5), Affine::number(3), 1)
        ));
        // Of entry values, only as the zone bounds them.
        let r1 = Affine::of(Base::entry(R1));
        assert!(entails(&zone, &Fact::less_eq(r1, r1, 0)));
        assert!(!entails(
            &zone,
            &Fact::less_eq(r1, Affine::of(Base::entry(R2)), 0)
        ));
    }

    #[test]
    fn values_are_equal_by_one_constant_or_one_identity() {
        let zone = Zone::default();
        let equal = |a: Value, b: Value| {
            entails(
                &zone,
                &Fact::Equal {
                    a,
                    b,
                    holding: Vec::new(),
                },
            )
        };
        assert!(equal(Value::number(7), Value::number(7)));
        assert!(!equal(Value::number(7), Value::number(8)));
        let r1 = Value::of(crate::domain::symbolic::Ident::Affine(Affine::of(
            Base::entry(R1),
        )));
        assert!(equal(r1.clone(), r1.clone()));
        assert!(!equal(r1, Value::default()));
    }

    #[test]
    fn an_unsigned_comparison_with_a_constant_bounds_the_other_side() {
        let unknown = Value::default();
        let facts = |comparison, left: &Value, right: &Value| {
            of_comparison(left, right, comparison, false, [Some(R1), None])
        };
        // r1 > 7: r1 from 8 up.
        let above = facts(Comparison::Above, &unknown, &Value::number(7)).unwrap();
        assert!(above.contains(&Fact::Within {
            value: unknown.clone(),
            holding: vec![R1],
            lo: 8,
            hi: u64::MAX
        }));
        // 0 > r1, unsigned: no number.
        assert_eq!(facts(Comparison::Above, &Value::number(0), &unknown), None);
        // Signed, no range: only bounds of affine forms, here none.
        let signed = of_comparison(
            &unknown,
            &Value::number(7),
            Comparison::Above,
            true,
            [None; 2],
        );
        assert_eq!(signed, Some(Vec::new()));
    }
}
