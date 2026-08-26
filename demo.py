"""Demo: run path planners on configurable scenarios with animation & benchmarking.

Usage:
    python demo.py                        # interactive visualization, all planners
    python demo.py --save                 # save PNGs to output/
    python demo.py --planner astar        # run single planner
    python demo.py --scenario maze        # maze obstacle layout
    python demo.py --bench                # benchmark all planners
    python demo.py --animate astar        # animate A* search process -> output/*.gif
"""

import argparse
import numpy as np
import sys
import os
import time

if "--save" in sys.argv or "--animate" in sys.argv:
    import matplotlib
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import patches

sys.path.insert(0, os.path.dirname(__file__))
from src.planners import (AStarPlanner, RRTPlanner, HybridAStarPlanner,
                           DijkstraPlanner, PRMPlanner)
from src.core import benchmark, shortcut_smooth, bspline_smooth
from src.utils import Visualizer

GRID_SIZE = 30


# --------------- scenario builders ---------------

def build_default_grid():
    grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = 1
    grid[8:13, 6:18] = 1
    grid[16:20, 14:28] = 1
    grid[22:26, 4:16] = 1
    return grid

def build_maze_grid():
    grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = 1
    # maze corridors
    grid[4:6, 2:20] = 1;    grid[4:6, 22:28] = 1
    grid[8:10, 4:28] = 1
    grid[12:14, 2:14] = 1;  grid[12:14, 16:26] = 1
    grid[16:18, 6:28] = 1
    grid[20:22, 2:20] = 1;  grid[20:22, 22:28] = 1
    grid[24:26, 4:26] = 1
    return grid

def build_narrow_grid():
    grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = 1
    # narrow corridor with two openings
    grid[5:25, 12:18] = 1
    grid[14, 12] = 0; grid[14, 17] = 0  # two small gaps
    grid[8:10, 18:28] = 1
    return grid

def build_parking_grid():
    grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = 1
    # parking bay layout
    grid[4:6, 0:22] = 1
    grid[4:22, 20:22] = 1
    grid[4:20, 26:28] = 1
    grid[12:14, 22:28] = 1
    grid[20:22, 22:30] = 1
    # cars (small blocks)
    grid[6:10, 2:6] = 1;   grid[6:10, 8:12] = 1
    grid[6:10, 14:18] = 1; grid[14:18, 2:6] = 1
    grid[14:18, 8:12] = 1; grid[14:18, 14:18] = 1
    return grid

SCENARIOS = {
    "default": (build_default_grid, (3, 3), (27, 27), (3.0, 3.0), (27.0, 27.0),
                (3.0, 3.0, np.pi / 4), (27.0, 27.0, 0.0)),
    "maze": (build_maze_grid, (2, 2), (27, 27), (2.0, 2.0), (27.0, 27.0),
             (2.0, 2.0, 0.0), (27.0, 27.0, 0.0)),
    "narrow": (build_narrow_grid, (2, 6), (27, 24), (6.0, 2.0), (24.0, 27.0),
               (6.0, 2.0, 0.0), (24.0, 27.0, 0.0)),
    "parking": (build_parking_grid, (2, 2), (27, 27), (2.0, 2.0), (27.0, 27.0),
                (2.0, 2.0, 0.0), (27.0, 27.0, 0.0)),
}


# --------------- demo runners ---------------

def demo_grid_planner(cls, grid, start, goal, title, save=False, color="lime"):
    print(f"  Running {cls.__name__}...")
    planner = cls(grid)
    path = planner.plan(start, goal)
    vis = Visualizer(title=title)
    vis.draw_grid(grid)
    vis.mark_start_goal(start[::-1], goal[::-1])
    if path:
        path_xy = [(c + 0.5, r + 0.5) for r, c in path]
        vis.draw_path(path_xy, color=color, label=f"{planner.name} ({len(path)} steps)")
        print(f"    Path: {len(path)} steps, expanded={planner.expanded_count}")
    else:
        print("    No path found!")
    vis.legend()
    if save:
        os.makedirs("output", exist_ok=True)
        fname = f"output/{cls.__name__.lower()}_result.png"
        vis.save(fname)
        print(f"    Saved to {fname}")
    else:
        vis.show()

def demo_rrt_planner(grid, start_xy, goal_xy, save=False):
    print("  Running RRT...")
    obstacles = [(8, 10, 1.5), (12, 10, 2.5), (16, 10, 1.5),
                 (18, 18, 2.5), (22, 18, 2.5), (26, 18, 2.0),
                 (6, 24, 1.5), (10, 24, 2.5), (14, 24, 1.5)]
    planner = RRTPlanner(obstacles=obstacles, x_range=(0, GRID_SIZE),
                         y_range=(0, GRID_SIZE), step_size=1.0,
                         goal_sample_rate=0.15, max_iter=800)
    path = planner.plan(start_xy, goal_xy)
    vis = Visualizer(title="RRT Path Planning (continuous 2D)")
    vis.draw_circle_obstacles(obstacles)
    vis.mark_start_goal(start_xy, goal_xy)
    if path:
        vis.draw_path(path, color="cyan", lw=2.5, label=f"RRT ({len(path)} nodes)")
        vis.draw_points(path[::3], marker="o", color="cyan", size=15, label="Waypoints")
        print(f"    Path: {len(path)} waypoints")
    else:
        print("    No path found!")
    vis.legend()
    if save:
        os.makedirs("output", exist_ok=True)
        vis.save("output/rrt_result.png")
        print("    Saved to output/rrt_result.png")
    else:
        vis.show()

def demo_prm_planner(grid, start_xy, goal_xy, save=False):
    print("  Running PRM...")
    obstacles = [(8, 10, 1.5), (12, 10, 2.5), (16, 10, 1.5),
                 (18, 18, 2.5), (22, 18, 2.5), (26, 18, 2.0),
                 (6, 24, 1.5), (10, 24, 2.5), (14, 24, 1.5)]
    planner = PRMPlanner(obstacles=obstacles, x_range=(0, GRID_SIZE),
                         y_range=(0, GRID_SIZE), n_samples=400, k_nearest=8)
    path = planner.plan(start_xy, goal_xy)
    vis = Visualizer(title="PRM Path Planning (roadmap + A* search)")
    vis.draw_circle_obstacles(obstacles)
    vis.mark_start_goal(start_xy, goal_xy)
    # Draw roadmap
    for key, node in planner.roadmap.items():
        for nb, _ in node.edges:
            vis.ax.plot([node.x, nb.x], [node.y, nb.y], color="blue", lw=0.3, alpha=0.25)
    if path:
        vis.draw_path(path, color="lime", lw=3.0, label=f"PRM ({len(path)} waypoints)")
        print(f"    Path: {len(path)} waypoints, roadmap nodes={len(planner.roadmap)}")
    else:
        print("    No path found!")
    vis.legend()
    if save:
        os.makedirs("output", exist_ok=True)
        vis.save("output/prm_result.png")
        print("    Saved to output/prm_result.png")
    else:
        vis.show()

def demo_hybrid_planner(grid, start_hyb, goal_hyb, save=False):
    print("  Running Hybrid A*...")
    planner = HybridAStarPlanner(grid=grid, cell_size=1.0, wheelbase=2.5,
                                 max_steer=np.pi / 5, n_steer=7, step_length=0.8)
    path = planner.plan(start_hyb, goal_hyb)
    vis = Visualizer(title="Hybrid A* Planning (kinematic bicycle model)")
    vis.draw_grid(grid)
    vis.mark_start_goal(start_hyb[:2], goal_hyb[:2])
    if path:
        vis.draw_path_with_heading(path, color="orange", lw=2.0,
                                    label=f"Hybrid A* raw ({len(path)} poses)", arrow_every=8)
        # Path smoothing
        path_xy = [(p[0], p[1]) for p in path]
        smoothed = bspline_smooth(shortcut_smooth(path_xy, grid), degree=3, res=200)
        vis.draw_path(smoothed, color="lime", lw=2.5,
                       label=f"Smoothed (B-spline, {len(smoothed)} pts)")
        print(f"    Path: {len(path)} poses, smoothed to {len(smoothed)} pts")
    else:
        print("    No path found!")
    vis.legend()
    if save:
        os.makedirs("output", exist_ok=True)
        vis.save("output/hybrid_astar_result.png")
        print("    Saved to output/hybrid_astar_result.png")
    else:
        vis.show()


# --------------- animation ---------------

def animate_astar(grid, start, goal, save_path="output/astar_anim.gif"):
    """Animate A* search: expanded cells → final path."""
    from matplotlib.animation import FuncAnimation, PillowWriter
    import heapq

    class AnimatedAStar(AStarPlanner):
        def plan_with_snapshots(self, start, goal, snap_interval=5):
            if self.grid[start] or self.grid[goal]:
                return None, []
            g_score = {start: 0.0}
            came_from = {}
            open_set = [(self.heuristic(start, goal), start)]
            closed = set()
            snapshots = []
            self.expanded_count = 0
            while open_set:
                _, current = heapq.heappop(open_set)
                if current == goal:
                    return self._reconstruct(came_from, current), snapshots
                if current in closed:
                    continue
                closed.add(current)
                self.expanded_count += 1
                if self.expanded_count % snap_interval == 0:
                    snapshots.append((list(closed), list(g_score.keys())))
                for dr, dc, mc in self._moves:
                    nr, nc = current[0] + dr, current[1] + dc
                    if not (0 <= nr < self.rows and 0 <= nc < self.cols):
                        continue
                    if self.grid[nr, nc]:
                        continue
                    tg = g_score[current] + mc
                    if tg < g_score.get((nr, nc), float("inf")):
                        g_score[(nr, nc)] = tg
                        came_from[(nr, nc)] = current
                        f = tg + self.heuristic((nr, nc), goal)
                        heapq.heappush(open_set, (f, (nr, nc)))
            return None, snapshots

    planner = AnimatedAStar(grid)
    path, snapshots = planner.plan_with_snapshots(start, goal, snap_interval=3)

    vis = Visualizer(title="A* Search Animation")
    fig, ax = vis.fig, vis.ax

    def update(frame_idx):
        ax.clear()
        ax.set_aspect("equal")
        ax.set_title(f"A* Search — Step {frame_idx * 3}")
        ax.imshow(grid, origin="lower", cmap="gray_r",
                  extent=[0, grid.shape[1], 0, grid.shape[0]], alpha=0.25)
        ax.scatter(start[1] + 0.5, start[0] + 0.5, c="cyan", s=200, marker="o", edgecolors="black", zorder=5)
        ax.scatter(goal[1] + 0.5, goal[0] + 0.5, c="magenta", s=200, marker="*", edgecolors="black", zorder=5)
        if frame_idx < len(snapshots):
            closed, _ = snapshots[frame_idx]
            if closed:
                cx = [c[1] + 0.5 for c in closed]
                cy = [c[0] + 0.5 for c in closed]
                ax.scatter(cx, cy, c="orange", s=10, alpha=0.4, zorder=2)
        else:
            # Final frame: draw path
            if path:
                px = [c[1] + 0.5 for c in path]
                py = [c[0] + 0.5 for c in path]
                ax.plot(px, py, "lime", lw=2.5, label=f"Path ({len(path)} steps)")
                ax.legend(loc="upper right")

    n_frames = len(snapshots) + 1
    ani = FuncAnimation(fig, update, frames=n_frames, interval=80, repeat=False)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    ani.save(save_path, writer=PillowWriter(fps=12))
    print(f"    Animation saved to {save_path}")


def animate_rrt(start_xy, goal_xy, save_path="output/rrt_anim.gif"):
    """Animate RRT tree growth."""
    from matplotlib.animation import FuncAnimation, PillowWriter

    obstacles = [(8, 10, 1.5), (12, 10, 2.5), (16, 10, 1.5),
                 (18, 18, 2.5), (22, 18, 2.5), (26, 18, 2.0),
                 (6, 24, 1.5), (10, 24, 2.5), (14, 24, 1.5)]
    planner = RRTPlanner(obstacles=obstacles, x_range=(0, GRID_SIZE),
                         y_range=(0, GRID_SIZE), step_size=1.0,
                         goal_sample_rate=0.15, max_iter=800)

    # Monkey-patch to record tree snapshots
    orig_plan = planner.plan
    tree_snapshots = []
    orig_extend = planner._collision_free

    def record_plan(start, goal):
        nodes = [RRTPlanner.__bases__[0].__init__ and None]  # dummy
        # Re-implement with recording
        from src.planners.rrt import RRTNode
        nodes_list = [RRTNode(*start)]
        for it in range(planner.max_iter):
            if np.random.random() < planner.goal_sample_rate:
                sx, sy = goal
            else:
                sx = np.random.uniform(planner.x_min, planner.x_max)
                sy = np.random.uniform(planner.y_min, planner.y_max)
            nearest = nodes_list[planner._nearest_idx(nodes_list, sx, sy)]
            dx, dy = sx - nearest.x, sy - nearest.y
            dist = (dx**2 + dy**2)**0.5
            if dist < 1e-6:
                continue
            new_x = nearest.x + dx / dist * min(planner.step_size, dist)
            new_y = nearest.y + dy / dist * min(planner.step_size, dist)
            if orig_extend(nearest.x, nearest.y, new_x, new_y):
                new_node = RRTNode(new_x, new_y, nearest)
                nodes_list.append(new_node)
                if it % 10 == 0:
                    tree_snapshots.append([(n.x, n.y) for n in nodes_list])
                if ((new_x - goal[0])**2 + (new_y - goal[1])**2)**0.5 <= planner.step_size:
                    if orig_extend(new_x, new_y, goal[0], goal[1]):
                        goal_node = RRTNode(*goal, new_node)
                        path = []
                        cur = goal_node
                        while cur is not None:
                            path.append((cur.x, cur.y))
                            cur = cur.parent
                        return path[::-1]
        return None

    path = record_plan(start_xy, goal_xy)

    vis = Visualizer(title="RRT Tree Growth Animation")
    fig, ax = vis.fig, vis.ax

    def update(frame_idx):
        ax.clear()
        ax.set_aspect("equal")
        ax.set_title(f"RRT — {frame_idx * 10} iterations")
        for cx, cy, r in obstacles:
            ax.add_patch(patches.Circle((cx, cy), r, fc="red", alpha=0.35, ec="darkred"))
        ax.scatter(*start_xy, c="cyan", s=200, marker="o", edgecolors="black", zorder=5)
        ax.scatter(*goal_xy, c="magenta", s=200, marker="*", edgecolors="black", zorder=5)
        if frame_idx < len(tree_snapshots):
            pts = tree_snapshots[frame_idx]
            if pts:
                xs, ys = zip(*pts)
                ax.scatter(xs, ys, c="blue", s=2, alpha=0.5)
        else:
            if path:
                xs, ys = zip(*path)
                ax.plot(xs, ys, "cyan", lw=2.5, label=f"Path ({len(path)} nodes)")
                ax.legend(loc="upper right")

    import matplotlib.patches as mpatches
    n_frames = len(tree_snapshots) + 1
    ani = FuncAnimation(fig, update, frames=n_frames, interval=60, repeat=False)
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    ani.save(save_path, writer=PillowWriter(fps=15))
    print(f"    Animation saved to {save_path}")


# --------------- benchmark ---------------

def run_benchmark(grid, start_grid, goal_grid, start_xy, goal_xy, start_hyb, goal_hyb):
    obstacles = [(8, 10, 1.5), (12, 10, 2.5), (16, 10, 1.5),
                 (18, 18, 2.5), (22, 18, 2.5), (26, 18, 2.0),
                 (6, 24, 1.5), (10, 24, 2.5), (14, 24, 1.5)]

    planners = [
        DijkstraPlanner(grid),
        AStarPlanner(grid),
        RRTPlanner(obstacles=obstacles, x_range=(0, GRID_SIZE),
                   y_range=(0, GRID_SIZE), step_size=1.0,
                   goal_sample_rate=0.15, max_iter=800),
        PRMPlanner(obstacles=obstacles, x_range=(0, GRID_SIZE),
                   y_range=(0, GRID_SIZE), n_samples=400, k_nearest=8),
    ]

    print(f"\n{'='*70}")
    print(f"  BENCHMARK — Planner Comparison  (grid={GRID_SIZE}x{GRID_SIZE})")
    print(f"{'='*70}")
    print(f"  {'Planner':<22} {'Time':>8}  {'Path':>8}  {'Expanded':>10}  {'Result'}")
    print(f"  {'-'*66}")

    for p in planners:
        t0 = time.perf_counter()
        if isinstance(p, (DijkstraPlanner, AStarPlanner)):
            path = p.plan(start_grid, goal_grid)
        elif isinstance(p, PRMPlanner):
            path = p.plan(start_xy, goal_xy)
        else:
            path = p.plan(start_xy, goal_xy)
        elapsed = (time.perf_counter() - t0) * 1000
        status = f"  {len(path)} steps" if path else "  FAIL"
        expanded = getattr(p, "expanded_count", 0)
        print(f"  {p.name:<22} {elapsed:>7.1f}ms  {len(path) if path else 0:>7}  {expanded:>10}  {status}")

    # Hybrid A* separately
    print(f"  {'-'*66}")
    hp = HybridAStarPlanner(grid=grid, cell_size=1.0, wheelbase=2.5,
                             max_steer=np.pi / 5, n_steer=7, step_length=0.8)
    t0 = time.perf_counter()
    path = hp.plan(start_hyb, goal_hyb)
    elapsed = (time.perf_counter() - t0) * 1000
    print(f"  {hp.name:<22} {elapsed:>7.1f}ms  {len(path) if path else 0:>7}  {'—':>10}  {'  ' + str(len(path)) + ' poses' if path else '  FAIL'}")

    # Key insight
    print(f"\n  Key insight: A* expands far fewer nodes than Dijkstra due to heuristic guidance.")
    if path:
        print(f"  Hybrid A* produces smooth, drivable paths respecting vehicle kinematics.\n")


# --------------- interactive mode ---------------

def interactive_demo(scenario="default"):
    """Click to add/remove obstacles and watch A* replan in real time."""
    sc = SCENARIOS[scenario]
    grid = sc[0]()
    start_grid, goal_grid = sc[1], sc[2]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.set_aspect("equal")
    ax.set_title(f"Interactive Mode — {scenario}  |  LEFT click: add obstacle  |  RIGHT click: remove  |  Close to exit")

    path_line = None
    scatter_expanded = None

    def redraw():
        nonlocal path_line, scatter_expanded
        ax.clear()
        ax.set_aspect("equal")
        ax.set_title(f"Interactive Mode — {scenario}  |  LEFT: add obstacle  |  RIGHT: remove")
        ax.imshow(grid, origin="lower", cmap="gray_r",
                  extent=[0, grid.shape[1], 0, grid.shape[0]], alpha=0.3)
        ax.scatter(start_grid[1] + 0.5, start_grid[0] + 0.5,
                  c="cyan", s=200, marker="o", edgecolors="black", zorder=5)
        ax.scatter(goal_grid[1] + 0.5, goal_grid[0] + 0.5,
                  c="magenta", s=200, marker="*", edgecolors="black", zorder=5)

        planner = AStarPlanner(grid)
        path = planner.plan(start_grid, goal_grid)
        if path:
            px = [c + 0.5 for r, c in path]
            py = [r + 0.5 for r, c in path]
            ax.plot(px, py, "lime", lw=2.5, label=f"Path ({len(path)} steps, expanded={planner.expanded_count})")
            ax.legend(loc="upper right")
        else:
            ax.text(0.5, 0.5, "NO PATH", transform=ax.transAxes,
                   ha="center", va="center", fontsize=24, color="red", alpha=0.6)
        fig.canvas.draw()

    def on_click(event):
        if event.inaxes != ax:
            return
        col = int(event.xdata)
        row = int(event.ydata)
        if not (0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]):
            return
        if (row, col) == start_grid or (row, col) == goal_grid:
            return

        if event.button == 1:  # Left: add obstacle
            grid[row, col] = 1
        elif event.button == 3:  # Right: remove
            grid[row, col] = 0
        redraw()

    fig.canvas.mpl_connect("button_press_event", on_click)
    redraw()
    plt.show()


def demo_rrt_star(grid, start_xy, goal_xy, save=False):
    """Demonstrate RRT* with cost-optimized path."""
    print("  Running RRT* (optimal sampling-based planner)...")
    obstacles = [(8, 10, 1.5), (12, 10, 2.5), (16, 10, 1.5),
                 (18, 18, 2.5), (22, 18, 2.5), (26, 18, 2.0),
                 (6, 24, 1.5), (10, 24, 2.5), (14, 24, 1.5)]
    # Run both RRT and RRT* to compare
    from src.planners import RRTStarPlanner
    rrt_planner = RRTPlanner(obstacles=obstacles, x_range=(0, GRID_SIZE),
                             y_range=(0, GRID_SIZE), step_size=1.0,
                             goal_sample_rate=0.15, max_iter=800)
    rrt_path = rrt_planner.plan(start_xy, goal_xy)
    rrtstar_planner = RRTStarPlanner(obstacles=obstacles, x_range=(0, GRID_SIZE),
                                      y_range=(0, GRID_SIZE), step_size=1.0,
                                      goal_sample_rate=0.15, max_iter=1500,
                                      search_radius=3.0)
    rrtstar_path = rrtstar_planner.plan(start_xy, goal_xy)

    vis = Visualizer(title="RRT vs RRT* — Path Quality Comparison")
    vis.draw_circle_obstacles(obstacles)
    vis.mark_start_goal(start_xy, goal_xy)

    if rrt_path:
        rrt_cost = sum(((rrt_path[i][0] - rrt_path[i-1][0])**2 +
                        (rrt_path[i][1] - rrt_path[i-1][1])**2)**0.5
                       for i in range(1, len(rrt_path)))
        vis.draw_path(rrt_path, color="cyan", lw=2.0, alpha=0.6,
                       label=f"RRT ({len(rrt_path)} pts, cost={rrt_cost:.1f})")
    if rrtstar_path:
        rrtstar_cost = sum(((rrtstar_path[i][0] - rrtstar_path[i-1][0])**2 +
                            (rrtstar_path[i][1] - rrtstar_path[i-1][1])**2)**0.5
                           for i in range(1, len(rrtstar_path)))
        vis.draw_path(rrtstar_path, color="lime", lw=2.5,
                       label=f"RRT* ({len(rrtstar_path)} pts, cost={rrtstar_cost:.1f})")
        print(f"    RRT* path: {len(rrtstar_path)} pts, cost={rrtstar_cost:.1f} (vs RRT cost)"
              if rrt_path else f"    RRT* path: {len(rrtstar_path)} pts")

    vis.legend()
    if save:
        os.makedirs("output", exist_ok=True)
        vis.save("output/rrtstar_result.png")
        print("    Saved to output/rrtstar_result.png")
    else:
        vis.show()


def demo_dstar_lite(grid, start_grid, goal_grid, save=False):
    """Demonstrate D* Lite dynamic replanning."""
    print("  Running D* Lite (dynamic replanning demo)...")
    from src.planners import DStarLitePlanner

    planner = DStarLitePlanner(grid)
    path1 = planner.plan(start_grid, goal_grid)

    if path1 is None:
        print("    Initial plan failed!")
        return

    # Simulate new obstacle appearing
    new_obs = [(12, 8), (12, 9), (12, 10), (12, 11), (12, 12)]
    for cell in new_obs:
        planner.update_obstacle(cell, True)
        grid[cell] = 1

    path2 = planner.replan(start_grid)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

    # Before
    ax1.set_title("D* Lite — Original Path")
    ax1.set_aspect("equal")
    ax1.imshow(grid, origin="lower", cmap="gray_r",
               extent=[0, grid.shape[1], 0, grid.shape[0]], alpha=0.3)
    ax1.scatter(start_grid[1] + 0.5, start_grid[0] + 0.5,
               c="cyan", s=200, marker="o", edgecolors="black", zorder=5)
    ax1.scatter(goal_grid[1] + 0.5, goal_grid[0] + 0.5,
               c="magenta", s=200, marker="*", edgecolors="black", zorder=5)
    if path1:
        px = [c + 0.5 for r, c in path1]
        py = [r + 0.5 for r, c in path1]
        ax1.plot(px, py, "lime", lw=2.5, label=f"Before ({len(path1)} steps)")

    # After — new obstacle in red
    ax2.set_title("D* Lite — Repaired Path (after obstacle added)")
    ax2.set_aspect("equal")
    ax2.imshow(grid, origin="lower", cmap="gray_r",
               extent=[0, grid.shape[1], 0, grid.shape[0]], alpha=0.3)
    for r, c in new_obs:
        ax2.add_patch(patches.Rectangle((c, r), 1, 1, fc="red", alpha=0.7))
    ax2.scatter(start_grid[1] + 0.5, start_grid[0] + 0.5,
               c="cyan", s=200, marker="o", edgecolors="black", zorder=5)
    ax2.scatter(goal_grid[1] + 0.5, goal_grid[0] + 0.5,
               c="magenta", s=200, marker="*", edgecolors="black", zorder=5)
    if path2:
        px = [c + 0.5 for r, c in path2]
        py = [r + 0.5 for r, c in path2]
        ax2.plot(px, py, "yellow", lw=2.5, label=f"After ({len(path2)} steps)")
    ax2.legend(loc="upper right")

    ax1.legend(loc="upper right")
    plt.suptitle(f"D* Lite: Incremental Replanning (expanded={planner.expanded_count} vs A* full re-plan)",
                 fontsize=13)
    import matplotlib.patches as mpatches2

    if save:
        os.makedirs("output", exist_ok=True)
        plt.savefig("output/dstar_lite_result.png", dpi=150, bbox_inches="tight")
        print("    Saved to output/dstar_lite_result.png")
    else:
        plt.show()


# --------------- main ---------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Autonomous Driving Path Planning Demo")
    parser.add_argument("--save", action="store_true", help="Save results as PNG images")
    parser.add_argument("--planner", choices=["astar", "dijkstra", "rrt", "rrt_star",
                        "prm", "hybrid", "dstar_lite", "all"],
                        default="all", help="Which planner to run")
    parser.add_argument("--scenario", choices=list(SCENARIOS.keys()),
                        default="default", help="Obstacle layout preset")
    parser.add_argument("--bench", action="store_true", help="Benchmark all planners")
    parser.add_argument("--animate", choices=["astar", "rrt"], default=None,
                        help="Generate search animation GIF")
    parser.add_argument("--interactive", action="store_true",
                        help="Interactive mode: click to place/remove obstacles")
    args = parser.parse_args()

    sc = SCENARIOS[args.scenario]
    grid = sc[0]()
    start_grid, goal_grid = sc[1], sc[2]
    start_xy, goal_xy = sc[3], sc[4]
    start_hyb, goal_hyb = sc[5], sc[6]

    if args.interactive:
        interactive_demo(args.scenario)
        sys.exit(0)

    if args.animate:
        print(f"Generating {args.animate} animation...")
        if args.animate == "astar":
            animate_astar(grid, start_grid, goal_grid, f"output/astar_anim_{args.scenario}.gif")
        elif args.animate == "rrt":
            animate_rrt(start_xy, goal_xy, f"output/rrt_anim_{args.scenario}.gif")
        sys.exit(0)

    if args.bench:
        run_benchmark(grid, start_grid, goal_grid, start_xy, goal_xy, start_hyb, goal_hyb)
        sys.exit(0)

    print("=" * 55)
    print("  Autonomous Driving Path Planning — Algorithm Comparison")
    print(f"  Scenario: {args.scenario}")
    print("  Dijkstra | A* | RRT | PRM | Hybrid A*")
    print("=" * 55)

    if args.planner in ("dijkstra", "all"):
        demo_grid_planner(DijkstraPlanner, grid, start_grid, goal_grid,
                          f"Dijkstra (uniform-cost) — {args.scenario}",
                          args.save, color="yellow")
    if args.planner in ("astar", "all"):
        demo_grid_planner(AStarPlanner, grid, start_grid, goal_grid,
                          f"A* (heuristic) — {args.scenario}",
                          args.save, color="lime")
    if args.planner in ("rrt", "all"):
        demo_rrt_planner(grid, start_xy, goal_xy, args.save)
    if args.planner in ("prm", "all"):
        demo_prm_planner(grid, start_xy, goal_xy, args.save)
    if args.planner in ("hybrid", "all"):
        demo_hybrid_planner(grid, start_hyb, goal_hyb, args.save)
    if args.planner in ("rrt_star", "all"):
        demo_rrt_star(grid, start_xy, goal_xy, args.save)
    if args.planner in ("dstar_lite", "all"):
        demo_dstar_lite(grid, start_grid, goal_grid, args.save)
