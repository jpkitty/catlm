use catlm_core::{CatLmError, ErrorPayload};
use catlm_db::DbError;
use catlm_engine::EngineError;
use catlm_gguf::GgufError;
use catlm_hf::HfError;
use catlm_server::GatewayError;
use serde::{Deserialize, Serialize};

/// Unified result alias for Tauri IPC commands and `AppState` operations.
pub type IpcResult<T> = std::result::Result<T, IpcError>;

/// Machine-readable error envelope serialized across Tauri IPC.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IpcError {
    pub code: String,
    pub message: String,
}

impl IpcError {
    pub fn new(code: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            code: code.into(),
            message: message.into(),
        }
    }

    pub fn invalid_input(message: impl Into<String>) -> Self {
        Self::new("invalid_input", message)
    }

    pub fn internal(message: impl Into<String>) -> Self {
        Self::new("internal_error", message)
    }
}

impl std::fmt::Display for IpcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "[{}] {}", self.code, self.message)
    }
}

impl std::error::Error for IpcError {}

impl From<ErrorPayload> for IpcError {
    fn from(payload: ErrorPayload) -> Self {
        Self {
            code: payload.code,
            message: payload.message,
        }
    }
}

impl From<CatLmError> for IpcError {
    fn from(err: CatLmError) -> Self {
        err.to_payload().into()
    }
}

impl From<GgufError> for IpcError {
    fn from(err: GgufError) -> Self {
        Self {
            code: "gguf_error".to_string(),
            message: err.to_string(),
        }
    }
}

impl From<EngineError> for IpcError {
    fn from(err: EngineError) -> Self {
        err.to_payload().into()
    }
}

impl From<GatewayError> for IpcError {
    fn from(err: GatewayError) -> Self {
        err.to_payload().into()
    }
}

impl From<DbError> for IpcError {
    fn from(err: DbError) -> Self {
        err.to_payload().into()
    }
}

impl From<HfError> for IpcError {
    fn from(err: HfError) -> Self {
        err.to_payload().into()
    }
}

impl From<tauri::Error> for IpcError {
    fn from(err: tauri::Error) -> Self {
        Self::new("tauri_error", err.to_string())
    }
}
