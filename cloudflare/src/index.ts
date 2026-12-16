// Cloudflare Worker in front of the AWAAZ container: every request goes to one container instance,
// which runs the FastAPI app (website + /analyze + /report + sample library) on port 8080.
import { Container } from "@cloudflare/containers";

export class AwaazContainer extends Container {
  defaultPort = 8080;   // uvicorn listens here (see ../Dockerfile)
  sleepAfter = "30m";   // keep it warm for 30 min after the last request (judging session)
}

interface Env {
  AWAAZ: DurableObjectNamespace<AwaazContainer>;
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    // one shared instance: the app keeps nothing between requests, and one warm container is enough for a demo
    const container = env.AWAAZ.getByName("awaaz-main");
    return container.fetch(request);
  },
};
