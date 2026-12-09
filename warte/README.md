# Warte

**Bus riders ask the connecting tram to wait.**

You're on a bus, your tram is at the platform, and it leaves just as your bus pulls in. Warte puts a small screen in the bus that lists the trams at the next stop. If you need one that's about to leave, you press **WARTE**. The tram driver sees "Bus 42, 3 riders, hold +35 s", the tram waits, and you walk over instead of running.

## How it works

```
 Bus passenger screen  ──press──▶  Warte engine  ──request──▶  Tram cab display
   (tablet by the doors)         (decides if a hold          (driver: hold / can't wait;
                                   is possible and safe)       silence = hold)
          ◀──────── "Tram 4 waits for you, platform B" ◀────────
```

1. **The bus shows its connections.** For each tram at the next stop, the engine works out when riders would reach the doors: *bus arrival + walking time + 5 s grace*.
2. **Each tram gets a verdict**, so the screen never offers a button that can't work:
   | Verdict | Screen shows |
   |---|---|
   | Riders get there in time anyway | "You'll make it · 55 s to spare" |
   | Hold needed and within limits | **WARTE** button: "Ask to wait 30 s" |
   | Hold needed but too long | "Can't be held · needs 90 s, limit 60 s" |
   | Bus still far away | "Button opens soon" |
3. **A press sends one request.** Further presses on the same bus add to the rider count the driver sees, never a second request.
4. **The driver has 8 s to decline.** Silence means hold, so the driver doesn't have to tap anything while driving. A chime sounds on a new request.
5. **The hold follows the bus live.** If the bus gets stuck in traffic the hold stretches, but never past the limit.
6. **The rider gets an answer**: "Tram 4 waits for you · platform B · until 12:04:35", or "Driver can't wait".

### Rules that protect the tram network

| Rule | Default | Why |
|---|---|---|
| Longest hold | 60 s | One bus can't make a whole tram line late. |
| No holds for a tram already this late | 120 s | A late tram isn't made later still. |
| Button opens when the bus is this close | 4 min | Nobody can hold a tram from across town. |
| Driver decision window | 8 s | Driving isn't interrupted by a tap. |

All of these live in `DEFAULT_POLICY` in `src/core.js`.

## Run it

Needs Node 20 or later. There are no dependencies to install.

```bash
cd warte
```

```bash
npm start
```

| URL | What it is |
|---|---|
| http://localhost:8080/ | Demo: street scene, bus screen and tram cab side by side |
| http://localhost:8080/bus?id=bus-42 | Bus screen alone (open on a tablet) |
| http://localhost:8080/tram?id=tram-4 | Tram cab alone (open on a phone) |

Open the bus screen and the tram cab on two different devices on the same network. Press WARTE on one and the other shows it straight away.

```bash
npm test
```

```bash
npm run build:standalone
```

The last command writes `dist/warte-demo.html`, a single file that runs the whole simulation in the browser with no server.

## Code

| File | Role |
|---|---|
| `src/core.js` | The decision engine: verdicts, requests, auto-accept, live hold, release. Pure logic, runs in Node and the browser. |
| `src/sim.js` | A scripted scenario that drives the engine: bus 42 to Central Station with trams 2, 4 and 7, and a traffic delay along the way. |
| `server.js` | Reference server, Node `http` only. State goes to screens over Server-Sent Events; actions come back as `POST /api/action`. |
| `public/` | The screens (`ui.js`), the demo page, and the single-screen bus and tram pages. |
| `test/core.test.js` | Tests for every rule above. |

## Going from prototype to real buses

- **Live vehicle data.** Replace `sim.js` with a feed from the operator's ITCS/AVL system (in Germany, the RBL via VDV 453/454) or GTFS-Realtime: bus arrival predictions and tram departures. The engine already takes `upsertVehicle` updates, so nothing else changes.
- **Walking times** per stop pair, measured once and stored in `network.transfers`.
- **Tram side.** Either a small screen in the cab, or a message through the operator's existing driver terminal and control centre (via the ITCS) instead of new hardware. The control centre can watch or override every hold.
- **Bus side.** A rugged tablet by the doors, or the existing passenger information display with a single physical WARTE button beside the stop button.
- **Abuse.** Requests are tied to a real bus near the stop and capped by policy, so the worst a prank can do is hold one tram for up to 60 s.
- **Related systems.** Many operators already run automatic connection protection (*Anschlusssicherung*) between scheduled lines. What Warte adds is real demand: the tram only waits when someone on the bus actually needs it, and the driver knows how many people are coming.
