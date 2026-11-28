// This software contains source code provided by NVIDIA Corporation.
//
// The NRD planner as a Zero plugin: NRD's library, compiled into this component, answers for a denoiser and its
// settings which textures it needs, which dispatches it makes, the constant bytes of each, and which of those bytes change
// from frame to frame. The plugin dispatches nothing. The methods are `plan`, `referenceConstants` and `describe`.

wit_bindgen::generate!({
    world: "zero-plugin",
    path: "wit/zero-plugin.wit",
    generate_all,
});

use exports::zero::plugin::plugin::Guest;
use serde_json::Value;
use zero::plugin::types::{
    ArgDescriptor, ByteSlot, LogLevel, MethodDescriptor, NamespaceDescriptor, PluginCall, PluginManifest, PluginResult,
    ReturnDescriptor, TickResult,
};
use zero::plugin::{zero_log, zero_ticks};

mod shim;

const NAMESPACE: &str = "nrd";

const BUILD_RECORD: &str = concat!(
    "name=", env!("CARGO_PKG_NAME"), "\n",
    "version=", env!("CARGO_PKG_VERSION"), "\n",
    "source=https://github.com/OrigoZero/NRD\n",
    "revision=", env!("ZERO_BUILD_REVISION"), "\n",
    "built=", env!("ZERO_BUILD_TIME"), "\n",
);

#[unsafe(link_section = "zero-build")]
#[used]
static BUILD: [u8; BUILD_RECORD.len()] = {
    let bytes = BUILD_RECORD.as_bytes();
    let mut out = [0u8; BUILD_RECORD.len()];
    let mut i = 0;
    while i < bytes.len() {
        out[i] = bytes[i];
        i += 1;
    }
    out
};

struct Planner;

fn refuse(why: impl Into<String>) -> PluginResult {
    PluginResult { value_json: String::new(), byte_slots: Vec::new(), error: Some(why.into()) }
}

fn method(name: &str, signature: &str, description: &str, args: Vec<ArgDescriptor>, returns: &str) -> MethodDescriptor {
    MethodDescriptor {
        name: name.into(),
        signature: signature.into(),
        description: description.into(),
        args,
        returns: Some(ReturnDescriptor { return_type: "table".into(), description: returns.into() }),
    }
}

fn arg(name: &str, arg_type: &str, description: &str, optional: bool) -> ArgDescriptor {
    ArgDescriptor { name: name.into(), arg_type: arg_type.into(), description: description.into(), optional }
}

impl Guest for Planner {
    async fn manifest() -> PluginManifest {
        let request = arg(
            "request",
            "{ denoiser: string, width: number, height: number, settings: { [string]: number | boolean }? }",
            "The denoiser (NRD's name, e.g. REBLUR_SPECULAR), the size of the view in pixels and the settings that differ from NRD's defaults",
            false,
        );
        PluginManifest {
            name: "nrd".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            description: "NRD's library as a planner: the plan of a denoiser as data".into(),
            namespaces: vec![NamespaceDescriptor {
                name: NAMESPACE.into(),
                methods: vec![
                    method(
                        "plan",
                        "nrd.plan(request) -> table",
                        "The plan of a denoiser: its texture pool, the dispatches of a frame with each resource's role, grid rule, constant block and per-frame fields, the first-use and reset clears. The static constant bytes come as the buffer `constants`",
                        vec![request.clone()],
                        "The plan, with `constants` as a buffer",
                    ),
                    method(
                        "referenceConstants",
                        "nrd.referenceConstants(request, frames) -> table",
                        "The constant bytes NRD's library writes for every dispatch of each of a list of synthetic frames, run in order",
                        vec![
                            request,
                            arg("frames", "{ { viewToClip, viewToClipPrev, worldToView, worldToViewPrev: {number}, jitter, jitterPrev: {number}, timeDelta, frameIndex: number, reset: boolean, size: {number}? } }", "The frames: matrices column-major (16 numbers), the jitter in pixels, the time step in milliseconds", false),
                        ],
                        "The dispatches of each frame (name, offset, length), with `constants` as a buffer",
                    ),
                    method("describe", "nrd.describe() -> table", "The NRD version, the revision of the fork, the denoisers and the settings keys this build knows", vec![], "The description"),
                ],
            }],
        }
    }

    async fn init(_config_json: String) -> Result<(), String> {
        zero_ticks::on_demand();
        zero_log::log(LogLevel::Info, &format!("nrd planner ready (fork revision {})", env!("ZERO_BUILD_REVISION")));
        Ok(())
    }

    async fn call(request: PluginCall) -> PluginResult {
        let args: Vec<Value> = match serde_json::from_str(&request.args_json) {
            Ok(Value::Array(a)) => a,
            _ => return refuse("the arguments are not a JSON array"),
        };
        match request.method.as_str() {
            "plan" => match shim::parse_request(args.first()) {
                Ok(req) => match shim::plan(&req) {
                    Ok(answer) => answered(answer),
                    Err(e) => refuse(e),
                },
                Err(e) => refuse(e),
            },
            "referenceConstants" => match shim::parse_request(args.first()) {
                Ok(req) => match shim::frames(args.get(1), &req) {
                    Ok(frames) => match shim::reference_constants(&req, &frames) {
                        Ok(answer) => answered(answer),
                        Err(e) => refuse(e),
                    },
                    Err(e) => refuse(e),
                },
                Err(e) => refuse(e),
            },
            "describe" => match shim::describe() {
                Ok(v) => PluginResult { value_json: v.to_string(), byte_slots: Vec::new(), error: None },
                Err(e) => refuse(e),
            },
            other => refuse(format!("nrd has no method '{other}'")),
        }
    }

    async fn tick(_delta_secs: f32) -> TickResult {
        TickResult { events: vec![] }
    }

    async fn shutdown() {}
}

/// The answer: the JSON of the shim with `constants` as a buffer beside it
fn answered(answer: shim::Answer) -> PluginResult {
    let mut value = answer.json;
    if let Value::Object(map) = &mut value {
        map.insert("constants".to_string(), Value::Null);
    }
    PluginResult {
        value_json: value.to_string(),
        byte_slots: vec![ByteSlot { pointer: "/constants".into(), bytes: answer.constants }],
        error: None,
    }
}

export!(Planner);
