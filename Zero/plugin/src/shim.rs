// This software contains source code provided by NVIDIA Corporation.
//
// The Rust side of the planner shim (Zero/plugin/shim/nrd_shim.h): requests in, answers out.

use serde_json::Value;
use std::ffi::CString;
use std::os::raw::c_char;

#[repr(C)]
struct Buffer {
    data: *mut u8,
    len: usize,
}

impl Buffer {
    const fn empty() -> Self {
        Buffer { data: std::ptr::null_mut(), len: 0 }
    }

    fn bytes(&self) -> Vec<u8> {
        if self.data.is_null() || self.len == 0 {
            Vec::new()
        } else {
            unsafe { std::slice::from_raw_parts(self.data, self.len) }.to_vec()
        }
    }

    fn text(&self) -> String {
        String::from_utf8_lossy(&self.bytes()).into_owned()
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe { zero_nrd_free(self) }
    }
}

unsafe extern "C" {
    fn zero_nrd_plan(
        denoiser: *const c_char,
        width: u32,
        height: u32,
        keys: *const *const c_char,
        values: *const f64,
        settings_num: usize,
        json: *mut Buffer,
        constants: *mut Buffer,
        error: *mut Buffer,
    ) -> i32;
    fn zero_nrd_reference_constants(
        denoiser: *const c_char,
        width: u32,
        height: u32,
        keys: *const *const c_char,
        values: *const f64,
        settings_num: usize,
        frames: *const f64,
        frames_num: usize,
        json: *mut Buffer,
        constants: *mut Buffer,
        error: *mut Buffer,
    ) -> i32;
    fn zero_nrd_describe(json: *mut Buffer) -> i32;
    fn zero_nrd_free(buffer: *mut Buffer);
}

/// The doubles of one synthetic frame (ZERO_NRD_FRAME_DOUBLES)
pub const FRAME_DOUBLES: usize = 73;

pub struct Request {
    denoiser: CString,
    width: u32,
    height: u32,
    keys: Vec<CString>,
    values: Vec<f64>,
}

pub struct Answer {
    pub json: Value,
    pub constants: Vec<u8>,
}

fn object<'a>(v: &'a Value, what: &str) -> Result<&'a serde_json::Map<String, Value>, String> {
    v.as_object().ok_or_else(|| format!("{what} must be a table"))
}

fn check_keys(map: &serde_json::Map<String, Value>, allowed: &[&str], what: &str) -> Result<(), String> {
    for k in map.keys() {
        if !allowed.contains(&k.as_str()) {
            return Err(format!("{what} has no key '{k}' (it has {})", allowed.join(", ")));
        }
    }
    Ok(())
}

pub fn parse_request(v: Option<&Value>) -> Result<Request, String> {
    let v = v.ok_or("the request is missing")?;
    let map = object(v, "the request")?;
    check_keys(map, &["denoiser", "width", "height", "settings"], "the request")?;
    let denoiser = map.get("denoiser").and_then(Value::as_str).ok_or("the request needs 'denoiser', a string")?;
    let dimension = |key: &str| -> Result<u32, String> {
        let n = map.get(key).and_then(Value::as_f64).ok_or_else(|| format!("the request needs '{key}', a number"))?;
        if n.fract() != 0.0 || !(1.0..=16384.0).contains(&n) {
            return Err(format!("'{key}' must be a whole number of pixels from 1 to 16384"));
        }
        Ok(n as u32)
    };
    let mut keys = Vec::new();
    let mut values = Vec::new();
    if let Some(settings) = map.get("settings") {
        for (k, val) in object(settings, "'settings'")? {
            let number = match val {
                Value::Number(n) => n.as_f64().unwrap_or(0.0),
                Value::Bool(b) => f64::from(u8::from(*b)),
                _ => return Err(format!("the setting '{k}' must be a number or a boolean")),
            };
            keys.push(CString::new(k.as_str()).map_err(|_| format!("the setting '{k}' has a NUL in its name"))?);
            values.push(number);
        }
    }
    Ok(Request {
        denoiser: CString::new(denoiser).map_err(|_| "the denoiser name has a NUL in it".to_string())?,
        width: dimension("width")?,
        height: dimension("height")?,
        keys,
        values,
    })
}

fn numbers(map: &serde_json::Map<String, Value>, key: &str, count: usize, default: Option<&[f64]>) -> Result<Vec<f64>, String> {
    match map.get(key) {
        None => default.map(<[f64]>::to_vec).ok_or_else(|| format!("the frame needs '{key}', {count} numbers")),
        Some(Value::Array(a)) if a.len() == count && a.iter().all(Value::is_number) => Ok(a.iter().filter_map(Value::as_f64).collect()),
        Some(_) => Err(format!("'{key}' must be {count} numbers")),
    }
}

/// The frames of `referenceConstants` as ZERO_NRD_FRAME_DOUBLES doubles each
pub fn frames(v: Option<&Value>, req: &Request) -> Result<Vec<f64>, String> {
    let list = v.ok_or("the frames are missing")?.as_array().ok_or("'frames' must be a list")?;
    let size = [f64::from(req.width), f64::from(req.height)];
    let mut out = Vec::with_capacity(list.len() * FRAME_DOUBLES);
    for (i, f) in list.iter().enumerate() {
        let what = format!("frame {}", i + 1);
        let map = object(f, &what)?;
        check_keys(
            map,
            &["viewToClip", "viewToClipPrev", "worldToView", "worldToViewPrev", "jitter", "jitterPrev", "timeDelta", "frameIndex", "reset", "size"],
            &what,
        )?;
        out.extend(numbers(map, "viewToClip", 16, None).map_err(|e| format!("{what}: {e}"))?);
        out.extend(numbers(map, "viewToClipPrev", 16, None).map_err(|e| format!("{what}: {e}"))?);
        out.extend(numbers(map, "worldToView", 16, None).map_err(|e| format!("{what}: {e}"))?);
        out.extend(numbers(map, "worldToViewPrev", 16, None).map_err(|e| format!("{what}: {e}"))?);
        out.extend(numbers(map, "jitter", 2, Some(&[0.0, 0.0])).map_err(|e| format!("{what}: {e}"))?);
        out.extend(numbers(map, "jitterPrev", 2, Some(&[0.0, 0.0])).map_err(|e| format!("{what}: {e}"))?);
        out.push(map.get("timeDelta").and_then(Value::as_f64).unwrap_or(16.6667));
        out.push(map.get("frameIndex").and_then(Value::as_f64).unwrap_or(i as f64));
        out.push(match map.get("reset") {
            Some(Value::Bool(true)) => 1.0,
            _ => 0.0,
        });
        out.extend(numbers(map, "size", 2, Some(&size)).map_err(|e| format!("{what}: {e}"))?);
    }
    debug_assert_eq!(out.len(), list.len() * FRAME_DOUBLES);
    Ok(out)
}

fn parse_json(buffer: &Buffer) -> Result<Value, String> {
    serde_json::from_str(&buffer.text()).map_err(|e| format!("the planner answered text that is not JSON: {e}"))
}

pub fn plan(req: &Request) -> Result<Answer, String> {
    let keys: Vec<*const c_char> = req.keys.iter().map(|k| k.as_ptr()).collect();
    let (mut json, mut constants, mut error) = (Buffer::empty(), Buffer::empty(), Buffer::empty());
    let status = unsafe {
        zero_nrd_plan(req.denoiser.as_ptr(), req.width, req.height, keys.as_ptr(), req.values.as_ptr(), keys.len(), &mut json, &mut constants, &mut error)
    };
    if status != 0 {
        return Err(error.text());
    }
    Ok(Answer { json: parse_json(&json)?, constants: constants.bytes() })
}

pub fn reference_constants(req: &Request, frames: &[f64]) -> Result<Answer, String> {
    let keys: Vec<*const c_char> = req.keys.iter().map(|k| k.as_ptr()).collect();
    let (mut json, mut constants, mut error) = (Buffer::empty(), Buffer::empty(), Buffer::empty());
    let status = unsafe {
        zero_nrd_reference_constants(
            req.denoiser.as_ptr(),
            req.width,
            req.height,
            keys.as_ptr(),
            req.values.as_ptr(),
            keys.len(),
            frames.as_ptr(),
            frames.len() / FRAME_DOUBLES,
            &mut json,
            &mut constants,
            &mut error,
        )
    };
    if status != 0 {
        return Err(error.text());
    }
    Ok(Answer { json: parse_json(&json)?, constants: constants.bytes() })
}

pub fn describe() -> Result<Value, String> {
    let mut json = Buffer::empty();
    if unsafe { zero_nrd_describe(&mut json) } != 0 {
        return Err("the planner cannot describe itself".into());
    }
    parse_json(&json)
}
