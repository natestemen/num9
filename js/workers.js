// Running engine work off the page: a pool of workers for all the engine's
// thinking, as many small independent jobs.

const WORKER = new URL("./worker.js", import.meta.url);
let nextId = 1;

function spawn() {
  return new Worker(WORKER, { type: "module" });
}

/// Workers sharing a queue of short jobs.
export class Pool {
  constructor(size) {
    this.workers = Array.from({ length: size }, spawn);
    this.idle = [...this.workers];
    this.queue = [];
    this.handlers = new Map();
    for (const w of this.workers) {
      w.onmessage = ({ data }) => {
        const job = this.handlers.get(data.id);
        this.handlers.delete(data.id);
        this.idle.push(w);
        if (job && !job.cancelled.value) job.resolve(data, job.msg);
        this.pump();
      };
    }
  }

  get size() {
    return this.workers.length;
  }

  static default() {
    const cores = navigator.hardwareConcurrency || 4;
    return new Pool(Math.max(1, Math.min(8, cores - 1)));
  }

  /// Queue jobs; `onResult(reply, request)` hears each as it finishes. Returns a
  /// function that cancels whatever hasn't run yet.
  submit(msgs, onResult) {
    const cancelled = { value: false };
    for (const msg of msgs) {
      const id = nextId++;
      this.queue.push({ msg: { ...msg, id }, cancelled, resolve: onResult });
    }
    this.pump();
    return () => {
      cancelled.value = true;
      this.queue = this.queue.filter((j) => j.cancelled !== cancelled);
    };
  }

  pump() {
    while (this.idle.length && this.queue.length) {
      const job = this.queue.shift();
      const w = this.idle.pop();
      this.handlers.set(job.msg.id, job);
      w.postMessage(job.msg);
    }
  }
}
