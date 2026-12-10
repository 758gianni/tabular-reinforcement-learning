'''A 2D Discrete GridWorld for Gymnasium (v1.x) with pygame graphics

Observation : Discrete(rows * cols)  -> state index = row * cols + col
Actions     : Discrete(4)            -> 0=left, 1=down, 2=right, 3=up
Rewards     : +1.0   reaching the goal            (terminates)
              -1.0   falling into lava            (terminates)
              -0.01  every step (encourages short paths)
              -0.05  extra penalty for bumping into a wall / border
'''

import gymnasium as gym
import numpy as np
import pygame
from gymnasium import spaces

# S = start, G = goal, L = lava, # = wall, . = free tile
DEFAULT_MAP = [
    'S...#...',
    '.##.#.L.',
    '....#.#.',
    '.L..#.#.',
    '..#...#.',
    '..#.L...',
    '.L..##L.',
    '......#G',
]


class GridWorldEnv(gym.Env):
    metadata = {
        'render_modes': ['human', 'rgb_array'],
        'render_fps': 10
    }

    # Action -> (d_row, d_col)
    _MOVES = {
        0: (0, -1),
        1: (1, 0),
        2: (0, 1),
        3: (-1, 0)
    }

    def __init__(self, render_mode=None, grid_map=None, cell_size=64):
        super().__init__()
        assert render_mode is None or render_mode in self.metadata['render_modes']
        self.render_mode = render_mode

        self.grid = [list(row) for row in (grid_map or DEFAULT_MAP)]
        self.n_rows = len(self.grid)
        self.n_cols = len(self.grid[0])
        self.cell = cell_size

        self.start_pos = self._find('S')
        self.agent_pos = self.start_pos

        self.observation_space = spaces.Discrete(self.n_rows * self.n_cols)
        self.action_space = spaces.Discrete(4)

        self.window = None
        self.clock = None

    # Helpers
    def _find(self, symbol):
        for r, row in enumerate(self.grid):
            for c, tile in enumerate(row):
                if tile == symbol:
                    return (r, c)

        raise ValueError(f'Map must contain a "{symbol}" tile')

    def _obs(self):
        return self.agent_pos[0] * self.n_cols + self.agent_pos[1]

    # Gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.agent_pos = self.start_pos

        if self.render_mode == 'human':
            self.render()

        return self._obs(), {
            'position': self.agent_pos
        }

    def step(self, action):
        r, c = self.agent_pos
        dr, dc = self._MOVES[int(action)]
        nr, nc = r + dr, c + dc

        reward = -0.01
        out_of_bounds = not (0 <= nr < self.n_rows and 0 <= nc < self.n_cols)
        if out_of_bounds or self.grid[nr][nc] == '#':
            nr, nc = r, c          # bump: stay in place
            reward -= 0.05

        self.agent_pos = (nr, nc)
        tile = self.grid[nr][nc]

        terminated = False
        if tile == 'G':
            reward, terminated = 1.0, True
        elif tile == 'L':
            reward, terminated = -1.0, True

        if self.render_mode == 'human':
            self.render()

        # truncation (time limit) is added by gym.make(..., max_episode_steps=N)
        return self._obs(), reward, terminated, False, {'position': self.agent_pos}

    # -------------------------------------------------------------- rendering
    def render(self):
        if self.render_mode is None:
            return None
        return self._draw()

    def _draw(self):
        size = (self.n_cols * self.cell, self.n_rows * self.cell)

        if self.window is None and self.render_mode == 'human':
            pygame.init()
            pygame.display.init()
            self.window = pygame.display.set_mode(size)
            pygame.display.set_caption('GridWorld')
        if self.clock is None:
            self.clock = pygame.time.Clock()

        canvas = pygame.Surface(size)
        canvas.fill((235, 235, 225))
        s = self.cell

        for r in range(self.n_rows):
            for c in range(self.n_cols):
                rect = pygame.Rect(c * s, r * s, s, s)
                tile = self.grid[r][c]

                if tile == '#':
                    pygame.draw.rect(canvas, (70, 70, 80), rect)
                    pygame.draw.rect(canvas, (95, 95, 105), rect.inflate(-10, -10), border_radius=4)
                elif tile == 'L':
                    pygame.draw.rect(canvas, (210, 60, 30), rect)
                    pygame.draw.circle(canvas, (255, 150, 40), rect.center, s // 3)
                    pygame.draw.circle(canvas, (255, 220, 90), rect.center, s // 6)
                elif tile == 'G':
                    pygame.draw.rect(canvas, (90, 190, 110), rect)
                    pole_x = rect.left + s // 3
                    pygame.draw.line(canvas, (60, 40, 20), (pole_x, rect.top + 10),
                                     (pole_x, rect.bottom - 10), 4)
                    pygame.draw.polygon(canvas, (250, 250, 250), [
                        (pole_x, rect.top + 10),
                        (rect.right - 12, rect.top + s // 3),
                        (pole_x, rect.top + 2 * s // 3 - 4),
                    ])
                elif tile == 'S':
                    pygame.draw.rect(canvas, (170, 205, 245), rect)

                pygame.draw.rect(canvas, (180, 180, 170), rect, 1)  # grid line

        # agent: a blue ball with eyes
        ar, ac = self.agent_pos
        center = (ac * s + s // 2, ar * s + s // 2)
        pygame.draw.circle(canvas, (30, 70, 180), center, s // 3)

        for dx in (-s // 10, s // 10):
            pygame.draw.circle(canvas, (255, 255, 255), (center[0] + dx, center[1] - s // 14), s // 14)
            pygame.draw.circle(canvas, (0, 0, 0), (center[0] + dx, center[1] - s // 14), s // 30)

        if self.render_mode == 'human':
            self.window.blit(canvas, canvas.get_rect())

            pygame.event.pump()
            pygame.display.update()

            self.clock.tick(self.metadata['render_fps'])

            return None

        return np.transpose(np.array(pygame.surfarray.pixels3d(canvas)), axes=(1, 0, 2))

    def close(self):
        if self.window is not None:
            pygame.display.quit()
            pygame.quit()
            self.window = None


# Registers the env so it can be created with gym.make('GridWorld-v0')
gym.register(id='GridWorld-v0', entry_point=GridWorldEnv, max_episode_steps=200)
