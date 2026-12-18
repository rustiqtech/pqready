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
    /// `low` is below `high` (`strict`), or at most it, read unsigned; `holding`, the registers
    /// each is in.
    UnsignedLess {
        low: Value,
        high: Value,
        strict: bool,
        holding: [Option<Reg>; 2],
    },
}

/// Where the numbers `v` may be lie, read unsigned, without going past the largest to zero: the
/// least and the greatest; every number where they go past it.
pub(crate) fn unsigned_range(v: &Value) -> (u64, u64) {
    let (lo, hi) = v.bounds().bounds();
    match lo <= hi {
        true => (lo, hi),
        false => (0, u64::MAX),
    }
}

/// For `low` below `high` (`strict`), or at most it, read unsigned: the ranges each may then be in
/// (`unsigned_range`), the lower no higher than the higher's greatest, the higher no lower than the
/// lower's least; None where none may be.
pub(crate) fn unsigned_ranges(low: &Value, high: &Value, strict: bool) -> Option<[(u64, u64); 2]> {
    let (lo_low, hi_low) = unsigned_range(low);
    let (lo_high, hi_high) = unsigned_range(high);
    let step = u64::from(strict);
    let hi_low = hi_low.min(hi_high.checked_sub(step)?);
    let lo_high = lo_high.max(lo_low.checked_add(step)?);
    (lo_low <= hi_low && lo_high <= hi_high).then_some([(lo_low, hi_low), (lo_high, hi_high)])
}

/// Whether numbers from `lo` up to `hi` read unsigned are the same read signed: none past
/// `i64::MAX`.
pub(crate) const fn signed_alike((_, hi): (u64, u64)) -> bool {
    hi <= i64::MAX as u64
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
        Fact::UnsignedLess {
            low, high, strict, ..
        } => {
            let ((_, hi_low), (lo_high, _)) = (unsigned_range(low), unsigned_range(high));
            let by_bounds = match strict {
                true => hi_low < lo_high,
                false => hi_low <= lo_high,
            };
            // Numbers none of which is past `i64::MAX` compare alike signed, as the zone bounds them.
            let alike = signed_alike(unsigned_range(low)) && signed_alike(unsigned_range(high));
            let by_zone = alike
                && low
                    .affine()
                    .zip(high.affine())
                    .is_some_and(|(a, b)| entails(zone, &Fact::less_eq(a, b, -i64::from(*strict))));
            by_bounds || by_zone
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
/// - Unsigned, with a constant: the other operand's numbers, read unsigned, are on that side of it;
///   between two values neither of which is a constant, the one is below the other, read unsigned.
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
        if single(left).is_none() && single(right).is_none() {
            let (low, high, strict, holding) = match comparison {
                Below => (left, right, true, holding),
                AtMost => (left, right, false, holding),
                Above => (right, left, true, [holding[1], holding[0]]),
                _ => (right, left, false, [holding[1], holding[0]]),
            };
            facts.push(Fact::UnsignedLess {
                low: low.clone(),
                high: high.clone(),
                strict,
                holding,
            });
        }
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

    #[test]
    fn of_two_values_one_below_the_other_unsigned_each_narrows_by_the_other() {
        let within = |lo: u64, hi: u64| Value {
            within: crate::domain::wrapped::Wrapped::from_to(lo, hi),
            ..Value::default()
        };
        // low < high, high at most 100: low at most 99; low at least 10: high at least 11.
        assert_eq!(
            unsigned_ranges(&within(10, u64::MAX), &within(0, 100), true),
            Some([(10, 99), (11, 100)])
        );
        // low at least 200, high at most 100: nothing.
        assert_eq!(
            unsigned_ranges(&within(200, 300), &within(0, 100), false),
            None
        );
        // An arc past the largest number to zero bounds nothing either way.
        let heap_or_null = Value {
            within: crate::domain::wrapped::Wrapped::from_to(0x3_0000_0008, 0),
            ..Value::default()
        };
        assert_eq!(
            unsigned_ranges(&heap_or_null, &within(0, 100), false),
            Some([(0, 100), (0, 100)])
        );
        // Entailed by bounds apart.
        let zone = Zone::default();
        let below = |low, high| Fact::UnsignedLess {
            low,
            high,
            strict: true,
            holding: [None; 2],
        };
        assert!(entails(&zone, &below(within(0, 9), within(10, 20))));
        assert!(!entails(&zone, &below(within(0, 10), within(10, 20))));
    }

    #[test]
    fn an_unsigned_comparison_of_two_values_says_one_is_below_the_other() {
        let (a, b) = (Value::default(), Value::default());
        let facts = of_comparison(&a, &b, Comparison::Above, false, [Some(R1), Some(R2)]).unwrap();
        assert_eq!(
            facts,
            [Fact::UnsignedLess {
                low: b,
                high: a,
                strict: true,
                holding: [Some(R2), Some(R1)],
            }]
        );
    }
}
