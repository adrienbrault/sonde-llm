//! A public recipe repository: `recipe init` scaffolds one, `recipe lint` checks it before every commit (prose, cards,
//! managed blocks and the licence of every file the image build copies in), and `render --readme` rewrites the
//! README's managed blocks.

pub mod blocks;
pub mod lint;
pub mod scaffold;
pub mod spdx;
