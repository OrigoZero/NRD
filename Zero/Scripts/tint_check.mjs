// This software contains source code provided by NVIDIA Corporation.
//
// Compiles every WGSL module in a directory with Tint, the WebGPU compiler of Chrome, through Dawn's node binding (the
// `webgpu` npm package), and creates a compute pipeline from each, so the browser's own checks (uniformity analysis, the
// per-stage resource limits of the default device) run on the generated shaders.
//
//   node tint_check.mjs <dir with *.wgsl> [<node_modules dir of the webgpu package>]
import fs from "node:fs";
import path from "node:path";
import { createRequire } from "node:module";

const dir = process.argv[2];
const modules = process.argv[3] ?? "D:/AgentStorage/cache/dawn-node/webgpu-0.6.2/node_modules";
if (!dir) {
    console.error("usage: node tint_check.mjs <dir> [node_modules]");
    process.exit(2);
}
const require = createRequire(path.join(modules, "x.js"));
const { create, globals } = require("webgpu");
Object.assign(globalThis, globals);
const gpu = create([]);
const adapter = await gpu.requestAdapter();
if (!adapter) {
    console.error("no WebGPU adapter");
    process.exit(2);
}
const device = await adapter.requestDevice();
console.log(`adapter: ${adapter.info?.description ?? adapter.info?.device ?? "unknown"} (${adapter.info?.backend ?? ""})`);

let failures = 0;
const files = fs.readdirSync(dir).filter((f) => f.endsWith(".wgsl")).sort();
for (const file of files) {
    const code = fs.readFileSync(path.join(dir, file), "utf8");
    const errors = [];
    device.pushErrorScope("validation");
    const module = device.createShaderModule({ code });
    const info = await module.getCompilationInfo();
    for (const m of info.messages) {
        if (m.type === "error") errors.push(`${m.lineNum}:${m.linePos} ${m.message}`);
    }
    let pipelineError = null;
    if (errors.length === 0) {
        try {
            await device.createComputePipelineAsync({ layout: "auto", compute: { module, entryPoint: "main" } });
        } catch (e) {
            pipelineError = String(e.message ?? e);
        }
    }
    const scope = await device.popErrorScope();
    if (errors.length || pipelineError || scope) {
        failures++;
        console.log(`FAIL ${file}`);
        for (const e of errors) console.log("  tint: " + e);
        if (pipelineError) console.log("  pipeline: " + pipelineError.split("\n")[0]);
        if (scope && !errors.length && !pipelineError) console.log("  validation: " + scope.message.split("\n")[0]);
    } else {
        console.log(`ok   ${file}`);
    }
}
console.log(`${files.length - failures}/${files.length} modules compile and make a compute pipeline`);
process.exit(failures ? 1 : 0);
