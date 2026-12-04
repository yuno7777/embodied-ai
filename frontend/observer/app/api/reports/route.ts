import fs from "node:fs";
import path from "node:path";
import { NextResponse } from "next/server";

const EXPORTS_ROOT = path.resolve(process.cwd(), "..", "..", "data", "exports");

function collectJsonReports(dir: string, filename: string, results: Array<{ path: string; data: unknown }>) {
  if (!fs.existsSync(dir)) return;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      collectJsonReports(full, filename, results);
    } else if (entry.isFile() && entry.name === filename) {
      try {
        const raw = fs.readFileSync(full, "utf-8");
        results.push({ path: path.relative(EXPORTS_ROOT, full).replace(/\\/g, "/"), data: JSON.parse(raw) });
      } catch {
        // ignore unreadable or partial local report files
      }
    }
  }
}

export async function GET() {
  const studies: Array<{ path: string; data: unknown }> = [];
  const oodMatrices: Array<{ path: string; data: unknown }> = [];
  collectJsonReports(EXPORTS_ROOT, "study_report.json", studies);
  collectJsonReports(EXPORTS_ROOT, "ood_matrix.json", oodMatrices);
  return NextResponse.json({ studies, ood_matrices: oodMatrices });
}
