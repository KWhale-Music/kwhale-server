//! Replacement v3 pipeline crate (Stage 4): Soulseek/VK/SC orchestration, verifier, night window, GigaAM FFI.

pub mod connectors_v3;
pub mod engine_v3;
#[allow(unsafe_code)]
pub mod gigaam_ffi;
pub mod media_utils;
pub mod metadata_ref;
pub mod night;
pub mod selection;
pub mod soulseek_client;
pub mod verifier;
pub mod worker;
