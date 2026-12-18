//! The program's allocator, for the analysis to take as the model's (`model::allocator`): the
//! cursor its code shows (`infer`), and the proof, by induction on the states the analysis reaches
//! with the model assumed, that the allocator is the model's (`proof`).

pub mod infer;
pub mod proof;
#[cfg(test)]
mod tests;
