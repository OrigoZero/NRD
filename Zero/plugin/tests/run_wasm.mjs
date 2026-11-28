// This software contains source code provided by NVIDIA Corporation.
//
// Runs a WebAssembly command built for wasm32-wasip1 (the planner's command line, built from the same sources as the
// plugin) under Node's WASI, with the program's arguments, standard input and output.
//
//   node run_wasm.mjs <module.wasm> [args...]
import { readFile } from "node:fs/promises";
import { WASI } from "node:wasi";

const [, , file, ...args] = process.argv;
const wasi = new WASI({ version: "preview1", args: [file, ...args], env: {}, stdin: 0, stdout: 1, stderr: 2, returnOnExit: true });
const module = await WebAssembly.compile(await readFile(file));
const instance = await WebAssembly.instantiate(module, wasi.getImportObject());
process.exitCode = wasi.start(instance);
