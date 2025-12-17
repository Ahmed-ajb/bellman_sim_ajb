import tkinter as tk
from tkinter import ttk, scrolledtext
import numpy as np
import threading
import time

# --- LOGIC ENGINE ---
class GridWorld:
    def __init__(self, size=4):
        self.size = size
        self.noise = 0.0  # Default noise
        self.gamma = 0.9  # Default patience
        self.values = np.zeros((size, size))
        self.policy = np.full((size, size), ' ')
        self.rewards = {}
        self.walls = set()
        self.actions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        self.action_names = ['UP', 'DOWN', 'LEFT', 'RIGHT']

    def is_valid(self, r, c):
        return 0 <= r < self.size and 0 <= c < self.size and (r, c) not in self.walls

    def get_next_state(self, r, c, action):
        nr, nc = r + action[0], c + action[1]
        if self.is_valid(nr, nc):
            return nr, nc
        return r, c

    def explain_calculation(self, r, c):
        """Generates a simplified, step-by-step explanation for students."""
        if (r, c) in self.rewards:
            val = self.rewards[(r, c)]
            return f"Cell ({r},{c}) is a TERMINAL state.\nReward: {val}\nFuture Value: 0 (Journey ends here)."
        
        if (r, c) in self.walls:
            return f"Cell ({r},{c}) is a WALL.\nThe agent cannot be here."

        lines = []
        lines.append(f"--- ANALYZING CELL ({r}, {c}) ---")
        lines.append(f"Current Value: {self.values[r,c]:.2f}")
        lines.append(f"Goals: Maximize (Immediate Reward + {self.gamma} * Future Value)\n")
        
        best_val = -float('inf')
        best_act = None
        
        for idx, action in enumerate(self.actions):
            move_name = self.action_names[idx]
            nr, nc = self.get_next_state(r, c, action)
            
            # Data for calculation
            prob_success = 1.0 - self.noise
            prob_fail = self.noise
            
            # Success scenario
            val_success = self.values[nr, nc]
            reward_s = self.rewards.get((nr, nc), 0) # Most rewards are 0 unless entered
            
            # Fail scenario (stay put)
            val_fail = self.values[r, c]
            reward_f = 0
            
            # The Math
            # Expected = P(Success)*(R + g*V_next) + P(Fail)*(R + g*V_curr)
            calc_success = prob_success * (reward_s + self.gamma * val_success)
            calc_fail = prob_fail * (reward_f + self.gamma * val_fail)
            total_val = calc_success + calc_fail
            
            # Teaching explanation
            lines.append(f"👉 Option: Move {move_name}")
            
            if self.noise == 0:
                # Simple explanation for deterministic
                neighbor_desc = "Standard Cell"
                if (nr,nc) in self.rewards: neighbor_desc = f"Reward Cell ({self.rewards[(nr,nc)]})"
                elif (nr,nc) == (r,c): neighbor_desc = "Wall/Boundary (Bump)"
                
                lines.append(f"   Land on: ({nr},{nc}) [{neighbor_desc}]")
                lines.append(f"   Math: {reward_s} (Reward) + {self.gamma} (Gamma) * {val_success:.2f} (Next Value)")
                lines.append(f"   Result = {total_val:.3f}")
            else:
                # Detailed stochastic explanation
                lines.append(f"   • Success ({int(prob_success*100)}%): Land on ({nr},{nc}). Value: {reward_s} + {self.gamma}*{val_success:.2f}")
                lines.append(f"   • Slip ({int(prob_fail*100)}%): Stay at ({r},{c}). Value: 0 + {self.gamma}*{val_fail:.2f}")
                lines.append(f"   • Weighted Average = {total_val:.3f}")

            lines.append("") # Empty line
            
            if total_val > best_val:
                best_val = total_val
                best_act = move_name
                
        lines.append(f"🏆 DECISION: The highest value is {best_val:.3f}.")
        lines.append(f"   The agent chooses: {best_act}")
        
        return "\n".join(lines)

    def update_single_cell(self, r, c):
        if (r, c) in self.rewards: return self.rewards[(r,c)], "END"
        
        best_val = -float('inf')
        best_act = ' '
        
        for idx, action in enumerate(self.actions):
            nr, nc = self.get_next_state(r, c, action)
            prob_success = 1.0 - self.noise
            prob_fail = self.noise
            
            reward_s = self.rewards.get((nr, nc), 0)
            val_s = self.values[nr, nc]
            val_f = self.values[r, c]
            
            total = prob_success * (reward_s + self.gamma * val_s) + \
                    prob_fail * (0 + self.gamma * val_f)
            
            if total > best_val:
                best_val = total
                best_act = self.action_names[idx]
                
        return best_val, best_act

# --- GUI ---
class EducationalApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Learn Reinforcement Learning: Bellman Equation")
        self.root.geometry("1100x700")
        
        # Styles
        self.style = ttk.Style()
        self.style.theme_use('clam')
        self.bg_color = "#f0f0f0"
        self.root.configure(bg=self.bg_color)
        
        self.gw = GridWorld()
        self.cell_size = 100
        
        self.init_layout()
        self.draw_grid()
        
    def init_layout(self):
        # Top Bar (Title)
        title_frame = tk.Frame(self.root, bg="#333333", pady=10)
        title_frame.pack(fill=tk.X)
        tk.Label(title_frame, text="The Bellman Explorer", bg="#333333", fg="white", font=("Helvetica", 18, "bold")).pack()
        
        # Main Content
        content = tk.Frame(self.root, bg=self.bg_color)
        content.pack(fill=tk.BOTH, expand=True, padx=20, pady=20)
        
        # LEFT: The Canvas (Grid)
        left_col = tk.Frame(content, bg=self.bg_color)
        left_col.pack(side=tk.LEFT, padx=20)
        
        self.canvas = tk.Canvas(left_col, width=400, height=400, bg="white", highlightthickness=2, highlightbackground="#999")
        self.canvas.pack()
        self.canvas.bind("<Button-1>", self.on_click)
        
        # Legend below canvas
        legend = tk.Frame(left_col, bg=self.bg_color, pady=10)
        legend.pack()
        self.create_legend_item(legend, "#ccffcc", "Goal (+1)")
        self.create_legend_item(legend, "#ffcccc", "Danger (-1)")
        self.create_legend_item(legend, "#555555", "Wall")
        self.create_legend_item(legend, "#ffffff", "Empty")
        
        # CENTER: Controls
        center_col = tk.Frame(content, bg=self.bg_color)
        center_col.pack(side=tk.LEFT, fill=tk.Y, padx=20)
        
        lbl_font = ("Helvetica", 10, "bold")
        
        tk.Label(center_col, text="🛠 Map Tools", bg=self.bg_color, font=lbl_font).pack(pady=(0,5))
        self.tool_var = tk.StringVar(value="inspect")
        modes = [("🔍 Inspect & Learn", "inspect"), ("🧱 Place Wall", "wall"), ("⛳ Set Goal (+1)", "goal"), ("🔥 Set Danger (-1)", "danger")]
        for text, val in modes:
            tk.Radiobutton(center_col, text=text, variable=self.tool_var, value=val, bg=self.bg_color, indicatoron=0, width=20, pady=5).pack(pady=2)

        tk.Label(center_col, text="⚙️ Parameters", bg=self.bg_color, font=lbl_font).pack(pady=(20,5))
        
        tk.Label(center_col, text="Chaos (Slip Chance)", bg=self.bg_color).pack()
        self.noise_slider = tk.Scale(center_col, from_=0, to=0.8, resolution=0.1, orient=tk.HORIZONTAL, bg=self.bg_color)
        self.noise_slider.pack()
        
        tk.Label(center_col, text="Patience (Gamma)", bg=self.bg_color).pack()
        self.gamma_slider = tk.Scale(center_col, from_=0.1, to=0.9, resolution=0.1, orient=tk.HORIZONTAL, bg=self.bg_color)
        self.gamma_slider.set(0.9)
        self.gamma_slider.pack()
        
        tk.Label(center_col, text="▶️ Actions", bg=self.bg_color, font=lbl_font).pack(pady=(20,5))
        tk.Button(center_col, text="Step Once (Think)", command=self.step, bg="#4CAF50", fg="white", font=("Arial", 11, "bold"), pady=5).pack(fill=tk.X, pady=2)
        tk.Button(center_col, text="Auto-Learn (Run)", command=self.run, bg="#2196F3", fg="white", pady=5).pack(fill=tk.X, pady=2)
        tk.Button(center_col, text="Reset Map", command=self.reset, bg="#f44336", fg="white", pady=5).pack(fill=tk.X, pady=2)

        # RIGHT: Explanation Panel
        right_col = tk.Frame(content, bg=self.bg_color)
        right_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        
        tk.Label(right_col, text="🧠 Agent's Brain (Calculation)", bg=self.bg_color, font=("Helvetica", 12, "bold")).pack(anchor="w")
        
        self.text_area = scrolledtext.ScrolledText(right_col, width=40, height=30, font=("Consolas", 10), padx=10, pady=10)
        self.text_area.pack(fill=tk.BOTH, expand=True)
        self.text_area.insert(tk.END, "Welcome!\n1. Draw Walls/Goals on the left.\n2. Click 'Inspect & Learn' and click a cell to see how the agent thinks.\n3. Click 'Step Once' to see the values spread.")

    def create_legend_item(self, parent, color, text):
        f = tk.Frame(parent, bg=self.bg_color)
        f.pack(side=tk.LEFT, padx=5)
        tk.Label(f, bg=color, width=2).pack(side=tk.LEFT)
        tk.Label(f, text=text, bg=self.bg_color, font=("Arial", 8)).pack(side=tk.LEFT)

    def draw_grid(self):
        self.canvas.delete("all")
        vals = self.gw.values
        max_val = np.max(vals) if np.max(vals) > 0 else 1
        
        for r in range(self.gw.size):
            for c in range(self.gw.size):
                x1, y1 = c * 100, r * 100
                x2, y2 = x1 + 100, y1 + 100
                
                # Default Color
                color = "white"
                
                # Value Heatmap (Yellow intensity)
                if vals[r,c] > 0 and (r,c) not in self.gw.rewards:
                    intensity = int(255 - (vals[r,c]/max_val)*100)
                    color = f"#ffff{intensity:02x}"
                
                txt = f"{vals[r,c]:.2f}"
                
                # Special States
                if (r,c) in self.gw.walls:
                    color = "#555555"
                    txt = ""
                elif (r,c) in self.gw.rewards:
                    rew = self.gw.rewards[(r,c)]
                    if rew > 0: color = "#ccffcc" # Green
                    else: color = "#ffcccc" # Red
                    # FIXED LINE HERE: used :+.0f instead of :+d
                    txt = f"{rew:+.0f}"
                
                self.canvas.create_rectangle(x1, y1, x2, y2, fill=color, outline="#ddd", width=2)
                
                # Text
                if (r,c) not in self.gw.walls:
                    self.canvas.create_text((x1+x2)/2, (y1+y2)/2, text=txt, font=("Arial", 14, "bold"))
                
                # Policy Arrows
                if (r,c) not in self.gw.walls and (r,c) not in self.gw.rewards and vals[r,c] > 0:
                    act = self.gw.policy[r,c]
                    cx, cy = (x1+x2)/2, (y1+y2)/2
                    if act == 'UP': self.draw_arrow(cx, cy, 0, -35)
                    elif act == 'DOWN': self.draw_arrow(cx, cy, 0, 35)
                    elif act == 'LEFT': self.draw_arrow(cx, cy, -35, 0)
                    elif act == 'RIGHT': self.draw_arrow(cx, cy, 35, 0)

    def draw_arrow(self, x, y, dx, dy):
        self.canvas.create_line(x, y, x+dx, y+dy, arrow=tk.LAST, width=3, fill="#333", arrowshape=(12,15,5))

    def on_click(self, event):
        c, r = event.x // 100, event.y // 100
        mode = self.tool_var.get()
        
        if mode == "inspect":
            self.gw.noise = self.noise_slider.get()
            self.gw.gamma = self.gamma_slider.get()
            explanation = self.gw.explain_calculation(r, c)
            self.text_area.delete('1.0', tk.END)
            self.text_area.insert(tk.END, explanation)
            return
            
        # Edit Mode
        if mode == "wall":
            if (r,c) in self.gw.walls: self.gw.walls.remove((r,c))
            else: 
                self.gw.walls.add((r,c))
                self.gw.rewards.pop((r,c), None)
        elif mode == "goal":
            self.gw.rewards[(r,c)] = 1.0
            self.gw.walls.discard((r,c))
        elif mode == "danger":
            self.gw.rewards[(r,c)] = -1.0
            self.gw.walls.discard((r,c))
            
        self.draw_grid()

    def step(self):
        new_v = self.gw.values.copy()
        new_p = np.empty(self.gw.values.shape, dtype=object)
        self.gw.noise = self.noise_slider.get()
        self.gw.gamma = self.gamma_slider.get()
        
        for r in range(self.gw.size):
            for c in range(self.gw.size):
                if (r,c) in self.gw.walls: continue
                val, act = self.gw.update_single_cell(r, c)
                new_v[r,c] = val
                new_p[r,c] = act
        
        self.gw.values = new_v
        self.gw.policy = new_p
        self.draw_grid()

    def run(self):
        def _run():
            for _ in range(15):
                self.step()
                time.sleep(0.15)
        threading.Thread(target=_run).start()

    def reset(self):
        self.gw.values = np.zeros((4,4))
        self.gw.policy = np.full((4,4), ' ')
        self.gw.walls.clear()
        self.gw.rewards.clear()
        self.draw_grid()
        self.text_area.delete('1.0', tk.END)

if __name__ == "__main__":
    root = tk.Tk()
    app = EducationalApp(root)
    root.mainloop()