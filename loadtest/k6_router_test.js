import http from "k6/http";
import { check, sleep } from "k6";
import { Counter, Trend } from "k6/metrics";

// Controlled k6 load test for RouteGuard (Milestone 9).
// Run with:
//   BASE_URL=http://localhost:8000 API_KEY=rg_dev_demo_key_change_me k6 run loadtest/k6_router_test.js

const BASE_URL = __ENV.BASE_URL || "http://localhost:8000";
const API_KEY = __ENV.API_KEY || "rg_dev_demo_key_change_me";

const cacheHits = new Counter("routeguard_cache_hits");
const cacheMisses = new Counter("routeguard_cache_misses");
const routerOverheadMs = new Trend("routeguard_router_overhead_ms", true);

export const options = {
  scenarios: {
    ramped_load: {
      executor: "ramping-vus",
      startVUs: 1,
      stages: [
        { duration: "15s", target: 5 },
        { duration: "30s", target: 10 },
        { duration: "15s", target: 0 },
      ],
    },
  },
  thresholds: {
    http_req_failed: ["rate<0.05"],
    http_req_duration: ["p(95)<2000"],
  },
};

const PROMPTS = [
  "Extract an email address from this text: hello@example.com",
  "Fix grammar in this sentence: He go to school yesterday.",
  "Debug a race condition in a concurrent service using Python asyncio.",
  "What is the capital of France?",
];

export default function () {
  const prompt = PROMPTS[Math.floor(Math.random() * PROMPTS.length)];
  const payload = JSON.stringify({
    model: "auto",
    messages: [{ role: "user", content: prompt }],
    temperature: 0,
    stream: false,
  });

  const res = http.post(`${BASE_URL}/v1/chat/completions`, payload, {
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${API_KEY}`,
    },
  });

  check(res, {
    "status is 200": (r) => r.status === 200,
    "has router model header": (r) => Boolean(r.headers["X-Router-Model"]),
    "has cache status header": (r) => Boolean(r.headers["X-Cache-Status"]),
  });

  const cacheStatus = res.headers["X-Cache-Status"];
  if (cacheStatus === "HIT") {
    cacheHits.add(1);
  } else if (cacheStatus === "MISS") {
    cacheMisses.add(1);
  }

  const overhead = parseFloat(res.headers["X-Router-Latency-Ms"] || "0");
  if (!Number.isNaN(overhead) && overhead > 0) {
    routerOverheadMs.add(overhead);
  }

  sleep(0.2);
}
