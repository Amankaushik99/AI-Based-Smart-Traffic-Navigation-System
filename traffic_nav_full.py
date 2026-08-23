
import tkinter as tk
from tkinter import ttk
import heapq, random, time
from collections import deque
# this is a traffic navigation system that uses various pathfinding algorithms to find the optimal path from a start point to an end point on a grid, considering walls and traffic density. The GUI allows users to set the grid size, choose an algorithm, adjust animation speed, and generate random maps with different traffic densities. The system supports BFS, DFS, Best-First Search, A*, Hill Climbing, and Minimax algorithms with alpha-beta pruning. It provides visual feedback on the search process and displays statistics such as nodes visited, path length, total cost, and execution time.
# this code is designed to be run in a Python environment with Tkinter installed. It creates a graphical interface where users can interactively set up a grid, place start and end points, draw walls, and visualize the execution of different pathfinding algorithms. The system also logs the execution details and provides a comparison of the algorithms based on their performance metrics.
# ── PALETTE ──────────────────────────────────────────────────────────────────
BG      = "#0a0e1a"
PANEL   = "#111827"
BORDER  = "#1e2d4a"
C_EMPTY = "#1a2540"
C_WALL  = "#374151"
C_START = "#059669"
C_END   = "#dc2626"
C_VIS   = "#3730a3"
C_FRONT = "#1d4ed8"
C_PATH  = "#d97706"
C_TL    = "#92400e"
C_TH    = "#7f1d1d"
ACCENT  = "#00d4ff"
GREEN   = "#10b981"
YELLOW  = "#f59e0b"
RED     = "#ef4444"
PURPLE  = "#7c3aed"
BLUE    = "#3b82f6"
ORANGE  = "#f97316"
T_MAIN  = "#e2e8f0"
T_DIM   = "#64748b"

EMPTY=0; WALL=1; START=2; END=3; TL=4; TH=5
COST={EMPTY:1, START:1, END:1, TL:3, TH:6}
# this is the heuristic function used in the A* and Best-First Search algorithms. It calculates the Manhattan distance between two points a and b, which is the sum of the absolute differences of their x and y coordinates. This heuristic is admissible and consistent for grid-based pathfinding, making it suitable for these algorithms.

def heur(a, b):
    return abs(a[0]-b[0]) + abs(a[1]-b[1])

def get_nbrs(r, c, R, C, grid):
    out = []
    for dr, dc in ((-1,0),(1,0),(0,-1),(0,1)):
        nr, nc = r+dr, c+dc
        if 0 <= nr < R and 0 <= nc < C and grid[nr][nc] != WALL:
            out.append((COST.get(grid[nr][nc], 1), nr, nc))
    return out

def rebuild(came, s, e):
    if e not in came: return []
    p, n = [], e
    while n is not None:
        p.append(n); n = came[n]
    p.reverse()
    return p if p and p[0] == s else []

def pcost(grid, path):
    return sum(COST.get(grid[r][c], 1) for r,c in path[1:-1])

def run_bfs(grid, s, e, R, C):
    q, came = deque([s]), {s: None}; order = []
    while q:
        n = q.popleft(); order.append(n)
        if n == e: break
        for _, nr, nc in get_nbrs(*n, R, C, grid):
            nb = (nr, nc)
            if nb not in came: came[nb] = n; q.append(nb)
    p = rebuild(came, s, e); return order, p, pcost(grid, p)

def run_dfs(grid, s, e, R, C):
    stk, came = [s], {s: None}; order = []
    while stk:
        n = stk.pop(); order.append(n)
        if n == e: break
        for _, nr, nc in get_nbrs(*n, R, C, grid):
            nb = (nr, nc)
            if nb not in came: came[nb] = n; stk.append(nb)
    p = rebuild(came, s, e); return order, p, pcost(grid, p)

def run_bestfirst(grid, s, e, R, C):
    heap, came = [(heur(s,e), s)], {s: None}; order = []
    while heap:
        _, n = heapq.heappop(heap); order.append(n)
        if n == e: break
        for _, nr, nc in get_nbrs(*n, R, C, grid):
            nb = (nr, nc)
            if nb not in came:
                came[nb] = n; heapq.heappush(heap, (heur(nb,e), nb))
    p = rebuild(came, s, e); return order, p, pcost(grid, p)

def run_astar(grid, s, e, R, C):
    g = {s: 0}; came = {s: None}; heap = [(heur(s,e), s)]; order = []
    while heap:
        _, n = heapq.heappop(heap); order.append(n)
        if n == e: break
        for cost, nr, nc in get_nbrs(*n, R, C, grid):
            nb = (nr, nc); ng = g[n] + cost
            if ng < g.get(nb, 1e9):
                g[nb] = ng; came[nb] = n
                heapq.heappush(heap, (ng + heur(nb,e), nb))
    p = rebuild(came, s, e); return order, p, g.get(e, 0)

def run_hillclimb(grid, s, e, R, C):
    cur, came, vis = s, {s: None}, {s}; order = [s]
    for _ in range(R*C*3):
        if cur == e: break
        cands = [(heur((nr,nc),e), cost, nr, nc)
                 for cost,nr,nc in get_nbrs(*cur, R, C, grid)
                 if (nr,nc) not in vis]
        if not cands:
            if order: cur = random.choice(order[-max(1,len(order)//4):]); continue
            break
        cands.sort()
        bh, _, nr, nc = cands[0]
        if bh >= heur(cur, e) and len(order) > 1:
            cur = random.choice(order[-max(1,len(order)//4):]); continue
        nb = (nr, nc); came[nb] = cur; cur = nb; vis.add(cur); order.append(cur)
    p = rebuild(came, s, e); return order, p, pcost(grid, p)

def run_minimax(grid, s, e, R, C):
    bo, bp, bc = run_astar(grid, s, e, R, C); order = list(bo)
    if not bp: return order, bp, bc
    best_p, best_c = bp, bc; alpha, beta = float('-inf'), float('inf')
    for adv in bp[1:-1][:6]:
        tmp = [row[:] for row in grid]; tmp[adv[0]][adv[1]] = WALL
        ro, rp, rc = run_astar(tmp, s, e, R, C); order.extend(ro)
        if rp and rc < best_c: best_c = rc; best_p = rp
        beta = min(beta, rc if rp else 1e9)
        if beta <= alpha: break
    return order, best_p, best_c

ALGOS = {
    "BFS": run_bfs, "DFS": run_dfs, "Best-First": run_bestfirst,
    "A*": run_astar, "Hill Climb": run_hillclimb, "Minimax": run_minimax
}

META = {
    "BFS":        ("#60a5fa","BFS — Breadth-First Search",
                   "Explores nodes level by level using a FIFO queue.\nGuarantees shortest path in unweighted graphs.\nUsed as the baseline comparison algorithm.",
                   "O(V+E)","O(V)","Yes"),
    "DFS":        ("#a78bfa","DFS — Depth-First Search",
                   "Explores as deep as possible using a LIFO stack.\nFast but NOT optimal — may find longer paths.\nGood for maze exploration and connectivity.",
                   "O(V+E)","O(V)","No"),
    "Best-First": ("#fbbf24","Best-First (Greedy)",
                   "Uses only heuristic h(n) = Manhattan distance.\nGreedy — rushes toward goal, ignores actual cost.\nFast but can miss the optimal path.",
                   "O(E logV)","O(V)","No"),
    "A*":         ("#34d399","A* — Optimal Pathfinding  [MAIN]",
                   "f(n) = g(n) + h(n)\ng(n): actual cost from start\nh(n): Manhattan distance heuristic\n\nCombines Dijkstra optimality with heuristic speed.\nThe gold standard for traffic navigation and GPS.",
                   "O(E logV)","O(V)","Yes"),
    "Hill Climb": ("#fb923c","Hill Climbing — Local Optimization",
                   "Always moves to the neighbor with best heuristic.\nCan get stuck in local optima — uses random restarts.\nFast local optimization, not globally optimal.",
                   "O(V*b)","O(1)","No"),
    "Minimax":    ("#f87171","Minimax + Alpha-Beta Pruning",
                   "Models traffic as an adversary (MAX player).\nNavigator is MIN player finding cheapest path.\nAlpha-Beta prunes: if beta <= alpha, stop.\nSimulates dynamic adversarial traffic conditions.",
                   "O(b^d/2)","O(bd)","Yes*"),
}


class App:
    PX = 42

    def __init__(self, root):
        self.root = root
        self.root.title("AI Smart Traffic Navigation System")
        self.root.configure(bg=BG)
        self.root.geometry("1300x820")
        self.root.minsize(1100, 700)
        self.rows = self.cols = 12
        self.grid_data = []
        self.start = self.end = None
        self.mode = "start"
        self.running = False
        self.algo_var = tk.StringVar(value="A*")
        self.speed_var = tk.IntVar(value=25)
        self.density_var = tk.IntVar(value=20)
        self.size_var = tk.IntVar(value=12)
        self.results = {}
        self._build()
        self._new_grid()
        self._log("Welcome! Generate a map, place Start & End, then run.", "info")

    def _build(self):
        self.root.columnconfigure(0, weight=0, minsize=230)
        self.root.columnconfigure(1, weight=1)
        self.root.columnconfigure(2, weight=0, minsize=245)
        self.root.rowconfigure(1, weight=1)
        self._header()
        self._left_panel()
        self._center_panel()
        self._right_panel()
        self._footer()

    def _header(self):
        h = tk.Frame(self.root, bg="#0d1b3e", pady=10)
        h.grid(row=0, column=0, columnspan=3, sticky="ew")
        tk.Label(h, text="🚦  AI-Based Smart Traffic Navigation System",
                 bg="#0d1b3e", fg=ACCENT, font=("Segoe UI", 17, "bold")).pack()
        tk.Label(h, text="BFS  ·  DFS  ·  Best-First  ·  A*  ·  Hill Climbing  ·  Minimax α-β",
                 bg="#0d1b3e", fg=T_DIM, font=("Segoe UI", 9)).pack(pady=(2,0))
        tk.Label(h, text="● MCA Intelligent Systems Project ●",
                 bg="#0d1b3e", fg=PURPLE, font=("Segoe UI", 8, "bold")).pack()

    def _left_panel(self):
        lf = tk.Frame(self.root, bg=PANEL, padx=10, pady=10)
        lf.grid(row=1, column=0, sticky="nsew", padx=(8,4), pady=6)
        self._sec(lf, "⚙  SETTINGS")
        self._lbl(lf, "Grid Size")
        fr = tk.Frame(lf, bg=PANEL); fr.pack(fill="x", pady=(0,6))
        self.sz_lbl = tk.Label(fr, text="12x12", bg=PANEL, fg=ACCENT,
                                font=("Courier",9,"bold"), width=5)
        self.sz_lbl.pack(side="right")
        tk.Scale(fr, from_=6, to=18, orient="horizontal", variable=self.size_var,
                 bg=PANEL, fg=ACCENT, troughcolor=BORDER, highlightthickness=0, bd=0,
                 showvalue=False,
                 command=lambda v: self.sz_lbl.config(text=f"{int(float(v))}x{int(float(v))}")
                 ).pack(side="left", fill="x", expand=True)
        self._lbl(lf, "Algorithm")
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("N.TCombobox", fieldbackground=C_EMPTY, background=C_EMPTY,
                         foreground=T_MAIN, selectbackground=PURPLE, selectforeground=T_MAIN,
                         arrowcolor=ACCENT)
        self.cb = ttk.Combobox(lf, textvariable=self.algo_var,
                                values=list(ALGOS.keys()), state="readonly",
                                style="N.TCombobox", width=20)
        self.cb.pack(fill="x", pady=(0,6))
        self.cb.bind("<<ComboboxSelected>>", lambda e: self._update_info())
        self._lbl(lf, "Animation Speed (ms)")
        fr2 = tk.Frame(lf, bg=PANEL); fr2.pack(fill="x", pady=(0,6))
        self.sp_lbl = tk.Label(fr2, text="25ms", bg=PANEL, fg=ACCENT,
                                font=("Courier",9,"bold"), width=5)
        self.sp_lbl.pack(side="right")
        tk.Scale(fr2, from_=5, to=200, orient="horizontal", variable=self.speed_var,
                 bg=PANEL, fg=ACCENT, troughcolor=BORDER, highlightthickness=0, bd=0,
                 showvalue=False,
                 command=lambda v: self.sp_lbl.config(text=f"{int(float(v))}ms")
                 ).pack(side="left", fill="x", expand=True)
        self._lbl(lf, "Traffic Density (%)")
        fr3 = tk.Frame(lf, bg=PANEL); fr3.pack(fill="x", pady=(0,10))
        self.td_lbl = tk.Label(fr3, text="20%", bg=PANEL, fg=ACCENT,
                                font=("Courier",9,"bold"), width=5)
        self.td_lbl.pack(side="right")
        tk.Scale(fr3, from_=0, to=60, orient="horizontal", variable=self.density_var,
                 bg=PANEL, fg=ACCENT, troughcolor=BORDER, highlightthickness=0, bd=0,
                 showvalue=False,
                 command=lambda v: self.td_lbl.config(text=f"{int(float(v))}%")
                 ).pack(side="left", fill="x", expand=True)
        for txt, cmd, col in [
            ("🗺  Generate Map",  self._gen_map,    BLUE),
            ("🎲  Random Points", self._rand_pts,   PURPLE),
            ("▶  Run Algorithm",  self._run,        GREEN),
            ("⚡  Compare All",   self._compare,    YELLOW),
            ("🔄  Clear Path",    self._clear_path, ORANGE),
            ("🗑  Reset Grid",    self._reset,      RED),
        ]:
            tk.Button(lf, text=txt, command=cmd, bg=col, fg="white",
                      activebackground=col, activeforeground="white",
                      font=("Segoe UI", 9, "bold"), bd=0, relief="flat",
                      cursor="hand2", pady=5).pack(fill="x", pady=2)
        self._sec(lf, "✏  CLICK MODE")
        self.mode_lbl = tk.Label(lf, text="▶ Place: START", bg=PANEL, fg=GREEN,
                                  font=("Segoe UI", 9, "bold"))
        self.mode_lbl.pack(pady=(0,8))
        self._sec(lf, "🗺  LEGEND")
        for color, label in [
            (C_START,"Start (S)"),(C_END,"End (E)"),(C_WALL,"Wall"),
            (C_VIS,"Visited"),(C_PATH,"Optimal Path"),
            (C_TL,"Light Traffic (~)"),(C_TH,"Heavy Traffic (X)"),
        ]:
            r = tk.Frame(lf, bg=PANEL); r.pack(fill="x", pady=1)
            tk.Label(r, bg=color, width=3, height=1).pack(side="left", padx=(0,6))
            tk.Label(r, text=label, bg=PANEL, fg=T_DIM, font=("Segoe UI",8)).pack(side="left")

    def _center_panel(self):
        cf = tk.Frame(self.root, bg=BG)
        cf.grid(row=1, column=1, sticky="nsew", padx=4, pady=6)
        cf.columnconfigure(0, weight=1)
        cf.rowconfigure(1, weight=1)
        sb = tk.Frame(cf, bg=PANEL, pady=6, padx=8)
        sb.grid(row=0, column=0, sticky="ew", pady=(0,4))
        self.svars = {}
        for lbl in ("Nodes Visited","Path Length","Time (ms)","Total Cost"):
            box = tk.Frame(sb, bg=BORDER, padx=1, pady=1)
            box.pack(side="left", padx=5)
            inn = tk.Frame(box, bg=PANEL, padx=14, pady=4); inn.pack()
            tk.Label(inn, text=lbl, bg=PANEL, fg=T_DIM,
                     font=("Segoe UI",7,"bold")).pack()
            v = tk.StringVar(value="—"); self.svars[lbl] = v
            tk.Label(inn, textvariable=v, bg=PANEL, fg=ACCENT,
                     font=("Courier",15,"bold")).pack()
        cw = tk.Frame(cf, bg=PANEL, bd=0)
        cw.grid(row=1, column=0, sticky="nsew")
        self.canvas = tk.Canvas(cw, bg=BG, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=8, pady=8)
        self.canvas.bind("<Button-1>", self._click)
        self.canvas.bind("<B1-Motion>", self._drag)
        tf = tk.Frame(cf, bg=PANEL)
        tf.grid(row=2, column=0, sticky="ew", pady=(4,0))
        tk.Label(tf, text="📊  Algorithm Comparison", bg=PANEL, fg=ACCENT,
                 font=("Segoe UI",10,"bold")).pack(anchor="w", padx=10, pady=(6,2))
        style = ttk.Style()
        style.configure("T.Treeview", background=PANEL, foreground=T_MAIN,
                         fieldbackground=PANEL, rowheight=22, font=("Courier",9))
        style.configure("T.Treeview.Heading", background=BORDER, foreground=ACCENT,
                         font=("Segoe UI",8,"bold"))
        style.map("T.Treeview", background=[("selected", PURPLE)])
        cols = ("Algorithm","Visited","Path Len","Cost","Time(ms)","Optimal")
        self.tree = ttk.Treeview(tf, columns=cols, show="headings",
                                  height=6, style="T.Treeview")
        for col, w in zip(cols, (110,70,70,70,80,90)):
            self.tree.heading(col, text=col)
            self.tree.column(col, width=w, anchor="center")
        self.tree.pack(fill="x", padx=10, pady=(0,8))
        for k,v in META.items():
            self.tree.tag_configure(k, foreground=v[0])
        self.tree.tag_configure("best", foreground=GREEN, font=("Courier",9,"bold"))

    def _right_panel(self):
        rf = tk.Frame(self.root, bg=PANEL, padx=10, pady=10, width=245)
        rf.grid(row=1, column=2, sticky="nsew", padx=(4,8), pady=6)
        rf.grid_propagate(False)
        self._sec(rf, "🧠  ALGORITHM INFO")
        self.info_title = tk.Label(rf, text="A* — Optimal Pathfinding  [MAIN]",
                                    bg=PANEL, fg="#34d399",
                                    font=("Segoe UI",10,"bold"), wraplength=215, justify="left")
        self.info_title.pack(anchor="w", pady=(0,4))
        self.info_text = tk.Text(rf, bg=C_EMPTY, fg=T_MAIN, font=("Segoe UI",8),
                                  wrap="word", height=8, bd=0, relief="flat",
                                  highlightthickness=1, highlightbackground=BORDER,
                                  state="disabled")
        self.info_text.pack(fill="x", pady=(0,6))
        self.cplx_frame = tk.Frame(rf, bg=PANEL)
        self.cplx_frame.pack(fill="x", pady=(0,8))
        self._sec(rf, "📋  EXECUTION LOG")
        lf = tk.Frame(rf, bg=C_EMPTY, highlightthickness=1, highlightbackground=BORDER)
        lf.pack(fill="both", expand=True)
        self.log_widget = tk.Text(lf, bg=C_EMPTY, fg=T_MAIN, font=("Courier",7),
                                   wrap="word", bd=0, relief="flat", state="disabled")
        sc = tk.Scrollbar(lf, command=self.log_widget.yview, bg=BORDER, troughcolor=BG)
        self.log_widget.configure(yscrollcommand=sc.set)
        sc.pack(side="right", fill="y")
        self.log_widget.pack(fill="both", expand=True, padx=3, pady=3)
        self.log_widget.tag_config("info",    foreground=ACCENT)
        self.log_widget.tag_config("success", foreground=GREEN)
        self.log_widget.tag_config("warn",    foreground=YELLOW)
        self.log_widget.tag_config("error",   foreground=RED)
        self.log_widget.tag_config("dim",     foreground=T_DIM)
        self._update_info()

    def _footer(self):
        f = tk.Frame(self.root, bg="#0d1b3e", pady=5)
        f.grid(row=2, column=0, columnspan=3, sticky="ew")
        tk.Label(f, text="AI Smart Traffic Navigation  |  MCA Intelligent Systems  |  BFS · DFS · Best-First · A* · Hill Climbing · Minimax α-β",
                 bg="#0d1b3e", fg=T_DIM, font=("Segoe UI",7)).pack()

    def _new_grid(self):
        self.rows = self.cols = self.size_var.get()
        self.grid_data = [[EMPTY]*self.cols for _ in range(self.rows)]
        self.start = self.end = None
        self.mode = "start"
        self._upd_mode()
        self._draw_all()

    def _draw_all(self):
        self.canvas.delete("all")
        px = self.PX
        self.canvas.config(width=self.cols*px, height=self.rows*px)
        for r in range(self.rows):
            for c in range(self.cols):
                self._draw_cell(r, c)

    def _draw_cell(self, r, c, override=None):
        px = self.PX
        x1, y1 = c*px+1, r*px+1
        x2, y2 = x1+px-3, y1+px-3
        pos = (r, c)
        if override:
            color = override
        elif pos == self.start: color = C_START
        elif pos == self.end:   color = C_END
        else:
            color = {EMPTY:C_EMPTY, WALL:C_WALL, TL:C_TL, TH:C_TH}.get(self.grid_data[r][c], C_EMPTY)
        self.canvas.delete(f"c{r}_{c}")
        self.canvas.delete(f"t{r}_{c}")
        self.canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline=BORDER,
                                      width=1, tags=f"c{r}_{c}")
        icon = None
        if pos == self.start:              icon = "S"
        elif pos == self.end:              icon = "E"
        elif self.grid_data[r][c] == TL:   icon = "~"
        elif self.grid_data[r][c] == TH:   icon = "X"
        if icon:
            self.canvas.create_text(x1+(px-4)//2, y1+(px-4)//2, text=icon,
                                     fill="white", font=("Segoe UI",10,"bold"),
                                     tags=f"t{r}_{c}")

    def _click(self, ev):
        if self.running: return
        r, c = ev.y//self.PX, ev.x//self.PX
        if 0 <= r < self.rows and 0 <= c < self.cols:
            self._handle(r, c)

    def _drag(self, ev):
        if self.running: return
        r, c = ev.y//self.PX, ev.x//self.PX
        if 0 <= r < self.rows and 0 <= c < self.cols:
            if self.mode == "wall" and (r,c) not in (self.start, self.end):
                self.grid_data[r][c] = WALL
                self._draw_cell(r, c)

    def _handle(self, r, c):
        pos = (r, c)
        if self.mode == "start":
            if self.start:
                self.grid_data[self.start[0]][self.start[1]] = EMPTY
                self._draw_cell(*self.start)
            self.start = pos; self.grid_data[r][c] = START
            self._draw_cell(r, c); self.mode = "end"
            self._log(f"Start set at ({r},{c})", "info")
        elif self.mode == "end":
            if pos == self.start: return
            if self.end:
                self.grid_data[self.end[0]][self.end[1]] = EMPTY
                self._draw_cell(*self.end)
            self.end = pos; self.grid_data[r][c] = END
            self._draw_cell(r, c); self.mode = "wall"
            self._log(f"End set at ({r},{c})", "info")
        elif self.mode == "wall":
            if pos in (self.start, self.end): return
            self.grid_data[r][c] = EMPTY if self.grid_data[r][c] == WALL else WALL
            self._draw_cell(r, c)
        self._upd_mode()

    def _upd_mode(self):
        m = {"start":("▶ Place: START", GREEN),
             "end":  ("▶ Place: END",   RED),
             "wall": ("▶ Draw WALLS (drag)", YELLOW)}
        t, col = m.get(self.mode, ("", T_DIM))
        self.mode_lbl.config(text=t, fg=col)

    def _gen_map(self):
        self._reset()
        d = self.density_var.get() / 100.0
        for r in range(self.rows):
            for c in range(self.cols):
                x = random.random()
                if   x < d*0.45: self.grid_data[r][c] = WALL
                elif x < d*0.65: self.grid_data[r][c] = TH
                elif x < d:      self.grid_data[r][c] = TL
        self._draw_all()
        self._log(f"Map generated {self.rows}x{self.cols}, density={self.density_var.get()}%", "info")

    def _rand_pts(self):
        free = [(r,c) for r in range(self.rows) for c in range(self.cols)
                if self.grid_data[r][c] in (EMPTY, START, END)]
        if len(free) < 2:
            self._log("Not enough free cells!", "error"); return
        if self.start: self.grid_data[self.start[0]][self.start[1]] = EMPTY
        if self.end:   self.grid_data[self.end[0]][self.end[1]] = EMPTY
        s, e = random.sample(free, 2)
        self.start, self.end = s, e
        self.grid_data[s[0]][s[1]] = START; self.grid_data[e[0]][e[1]] = END
        self.mode = "wall"; self._upd_mode(); self._draw_all()
        self._log(f"Start={s}  End={e}", "info")

    def _reset(self):
        self._new_grid(); self._clr_stats(); self._clr_table()
        self._log("Grid reset.", "dim")

    def _clear_path(self):
        self._draw_all(); self._clr_stats()
        self._log("Path cleared.", "dim")

    def _run(self):
        if self.running: return
        if not self.start or not self.end:
            self._log("Set Start and End first!", "error"); return
        self._clear_path()
        algo = self.algo_var.get()
        self._log(f"Running {algo}...", "info")
        t0 = time.time()
        order, path, cost = ALGOS[algo](self.grid_data, self.start, self.end, self.rows, self.cols)
        elapsed = round((time.time()-t0)*1000, 2)
        self._animate(order, path, algo, elapsed, cost)

    def _animate(self, order, path, algo, elapsed, cost):
        self.running = True
        delay = self.speed_var.get()
        path_set = set(path)
        def step(i):
            if i < len(order):
                n = order[i]
                if n not in (self.start, self.end) and n not in path_set:
                    self._draw_cell(*n, override=C_VIS)
                self.root.after(delay, lambda: step(i+1))
            else:
                for idx, n in enumerate(path):
                    if n not in (self.start, self.end):
                        self.root.after(idx*max(delay,15),
                                        lambda x=n: self._draw_cell(*x, override=C_PATH))
                self.root.after(len(path)*max(delay,15)+150,
                                lambda: self._done(order, path, algo, elapsed, cost))
        step(0)

    def _done(self, order, path, algo, elapsed, cost):
        self.running = False
        if self.start: self._draw_cell(*self.start)
        if self.end:   self._draw_cell(*self.end)
        v = len(set(order)); pl = len(path)
        self.svars["Nodes Visited"].set(str(v))
        self.svars["Path Length"].set(str(pl))
        self.svars["Time (ms)"].set(str(elapsed))
        self.svars["Total Cost"].set(str(cost))
        self.results[algo] = {"v":v,"p":pl,"c":cost,"t":elapsed,"opt":algo in("BFS","A*")}
        self._upd_table()
        if path: self._log(f"✅ {algo} | Visited={v} Path={pl} Cost={cost} Time={elapsed}ms", "success")
        else:    self._log(f"❌ {algo}: No path found!", "error")

    def _compare(self):
        if not self.start or not self.end:
            self._log("Set Start and End first!", "error"); return
        self.results = {}
        self._log("── Comparing all algorithms ──", "info")
        for name, fn in ALGOS.items():
            t0 = time.time()
            order, path, cost = fn(self.grid_data, self.start, self.end, self.rows, self.cols)
            elapsed = round((time.time()-t0)*1000, 2)
            v = len(set(order)); pl = len(path)
            self.results[name] = {"v":v,"p":pl,"c":cost,"t":elapsed,"opt":name in("BFS","A*")}
            sym = "✅" if path else "❌"
            self._log(f"{sym} {name:12} V={v:4} P={pl:3} C={cost:5} {elapsed}ms", "dim")
        self._upd_table()
        self._log("── Done ──", "success")

    def _clr_table(self):
        for i in self.tree.get_children(): self.tree.delete(i)

    def _upd_table(self):
        self._clr_table()
        costs = [d["c"] for d in self.results.values() if d["c"] > 0]
        best = min(costs) if costs else None
        for name, d in self.results.items():
            opt = "Yes" if d["opt"] else "No"
            tag = "best" if d["c"] == best and best else name
            self.tree.insert("","end", values=(
                name, d["v"], d["p"] or "—", d["c"] or "—", d["t"], opt
            ), tags=(tag,))

    def _update_info(self):
        a = self.algo_var.get()
        col, title, desc, tc, sc, opt = META.get(a, META["A*"])
        self.info_title.config(text=title, fg=col)
        self.info_text.config(state="normal")
        self.info_text.delete("1.0","end")
        self.info_text.insert("end", desc)
        self.info_text.config(state="disabled")
        for w in self.cplx_frame.winfo_children(): w.destroy()
        for lbl, val in (("Time",tc),("Space",sc),("Optimal",opt)):
            f = tk.Frame(self.cplx_frame, bg=C_EMPTY,
                          highlightthickness=1, highlightbackground=BORDER)
            f.pack(side="left", padx=2, pady=2)
            tk.Label(f, text=lbl, bg=C_EMPTY, fg=T_DIM,
                     font=("Segoe UI",6,"bold")).pack(padx=5, pady=(2,0))
            tk.Label(f, text=val, bg=C_EMPTY, fg=col,
                     font=("Courier",8,"bold")).pack(padx=5, pady=(0,2))

    def _log(self, msg, tag="dim"):
        self.log_widget.config(state="normal")
        ts = time.strftime("%H:%M:%S")
        self.log_widget.insert("end", f"[{ts}] {msg}\n", tag)
        self.log_widget.see("end")
        self.log_widget.config(state="disabled")

    def _clr_stats(self):
        for v in self.svars.values(): v.set("—")

    def _sec(self, p, txt):
        tk.Label(p, text=txt, bg=PANEL, fg=ACCENT,
                 font=("Segoe UI",8,"bold")).pack(anchor="w", pady=(8,2))
        tk.Frame(p, bg=BORDER, height=1).pack(fill="x", pady=(0,5))

    def _lbl(self, p, txt):
        tk.Label(p, text=txt, bg=PANEL, fg=T_DIM,
                 font=("Segoe UI",8)).pack(anchor="w")


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
