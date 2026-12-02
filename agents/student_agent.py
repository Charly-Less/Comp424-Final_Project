"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     copy_state, top_view, LINES, state_key)
from constants import *
import time
import numpy as np
WIN_SCORE = 1000000
MAX_DEPTH = 20
TIME_MARGIN = 0.35
CONTEMPT = 50       # reaching the ply cap counts as slightly worse than even
TEMPO_BONUS = 5000  # a completable line for the side to move is a near-win
EVAL_CACHE_MAX = 200000  # bounds memory and the cost of clearing the cache
# seed to test: 266688

class SearchTimeout(Exception):
    """Stop the unfinished iteration and keep the last complete result."""

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.turns = 0
        self.completed_depth = 0
        self.nodes = 0
        self.cutoffs = 0
        self.timed_out = False
        self.last_score = None
        self.last_step_seconds = 0.0
        self._deadline = float("inf")
        self._preferred = {}
        self.eval_cache = {}
        self.eval_cache_hits = 0
        self.leaf_nodes = 0
        self.last_breadth = 0
        self.preferred_cutoffs = 0
        self.stats = []
        self.game_number = 0
        self.obstacle = None


    def compute_line_potential(self,line, owners,player,opponent):
        """ Computes the line potential score for one line"""


        my_count = 0
        opp_count = 0
        multiplier = [0,5,20,100,500]
        for r,c in line:
            if owners[r,c] == OBSTACLE:
                return 0
            elif owners[r,c] == player:
                my_count += 1
                
            elif owners[r,c] == opponent:
                opp_count += 1

        if opp_count != 0 and my_count != 0:
            return 0
        elif opp_count == 0:
            return multiplier[my_count]
        else:
            return -multiplier[opp_count]
     

    def line_potential(self,owners,player,opponent):
        """Sums the line_potential for all lines"""
        score = 0
        for line in LINES[WIN_LENGTH]:
            score += self.compute_line_potential(line,owners,player,opponent)
        return score  
    
    
    def largest_in_reserve(self, reserves, who):
        """Largest piece size 'who' can still place"""
        for s in (LARGE, MEDIUM, SMALL):
            if reserves[who, s] > 0:
                return s
        return -1
    
    def count_threats(self, owners, sizes, reserves, who, other):
        """Lines where who has 3 and can complete the 4th next turn."""
        n = 0 # number of threats
        biggest = self.largest_in_reserve(reserves, who)
        for line in LINES[WIN_LENGTH]: # List of every possible winning line on the board
            cells = [owners[r,c] for r,c in line] # owners = who owns top piece on each square
            if OBSTACLE in cells or cells.count(who) != WIN_LENGTH - 1: # OBSTACLE = blocked square
                continue
            r,c = next((r,c) for r,c in line if owners[r,c] != who)
            if owners[r,c] == EMPTY:
                n += 1
            elif owners[r,c] == other and sizes[r,c] < biggest: # Opponents piece is on top of 4th square and their piece is smaller than the largest pieces we have in reserve 
                n += 1
        return n
    
    def threat_score(self, owners, sizes, reserves, player, opponent, to_move):
        mine = self.count_threats(owners, sizes, reserves, player, opponent)
        theirs = self.count_threats(owners, sizes, reserves, opponent, player)
        # Whoever moves next can complete any open threat immediately.
        if to_move == player and mine:
            return TEMPO_BONUS
        if to_move == opponent and theirs:
            return -TEMPO_BONUS
        score = 50 * mine - 60 * theirs # Opponent threats mean more because their threat means we might lose, so blocking is more important
        if mine >= 2: # If 2 or more threats at once, opponent can only block one per turn, so will probably win
            score += 200
        if theirs >= 2:
            score -=250
        return score
    
    def uncover_risk(self, board, owners, sizes, player, opponent):
        """
        Penalty for our pieces covering opponent pieces in important lines.
        """
        if not ALLOW_MOVES:
            return 0  # pieces never move, so nothing can be uncovered
        penalty = 0

        for line in LINES[WIN_LENGTH]:
            cells = [owners[r, c] for r, c in line]

            # Our other pieces in the line still block it after an uncover.
            if OBSTACLE in cells or cells.count(player) != 1:
                continue

            for r, c in line:

                # We only care about our top pieces
                if owners[r, c] != player:
                    continue

                below = [
                    board[r, c, s]
                    for s in range(sizes[r, c])
                    if board[r, c, s] != EMPTY
                ]

                if not below or below[-1] != opponent:
                    continue

                # Imagine our piece wasn't there
                opp_count = cells.count(opponent)

                if opp_count == 3:
                    penalty -= 100      # immediate win revealed

                elif opp_count == 2:
                    penalty -= 30       # creates strong threat

                elif opp_count == 1:
                    penalty -= 10       # mild danger

        return penalty

    def evaluate(self, board, reserves, player, opponent, to_move):
        """Overall evaluation: line potential + threats + uncover risk."""
        key = state_key(board, reserves, to_move)

        cached = self.eval_cache.get(key)
        if cached is not None:
            self.eval_cache_hits += 1
            return cached
        
        
        owners, sizes = top_view(board)
        score =  (self.line_potential(owners, player, opponent) 
        + self.threat_score(owners, sizes, reserves, player, opponent, to_move)
        + self.uncover_risk(board, owners, sizes, player, opponent))
            
        if len(self.eval_cache) < EVAL_CACHE_MAX:
            self.eval_cache[key] = score
        return score     

    def _check_time(self):
        if time.perf_counter() >= self._deadline:
            raise SearchTimeout

    def _ordered_moves(self, board, moves, player, preferred=None):
        """Try the previous best move, covers, then placements first.
        This changes only the visit order. Every move remains eligible.
        """
        owners, _ = top_view(board)
        return sorted(moves, key=lambda move: (
            move == preferred,
            owners[move.dest] == 3 - player,
            move.src is None,
            move.size,
        ), reverse=True)

    def minimax(self, board, reserves, depth, alpha, beta,
                current_player, root_player, ply=0):
        """Alpha-beta search with deadline and official endgame precedence."""
        self._check_time()
        self.nodes += 1
        winner = check_winner(board, 3 - current_player, WIN_LENGTH)
        if winner:
            self.leaf_nodes += 1
            return WIN_SCORE + depth if winner == root_player else -WIN_SCORE - depth
        # A line on the last allowed move still wins before the draw check.
        if ply >= MAX_PLIES:
            return -CONTEMPT
        # Evaluate before generating moves: leaves are most of the tree.
        if depth == 0 and ALLOW_MOVES:
            self.leaf_nodes += 1
            return self.evaluate(board, reserves, root_player, 3 - root_player,
                                 current_player)

        moves = get_valid_moves(board, reserves, current_player, ALLOW_MOVES)
        if not moves:
            if ALLOW_MOVES:
                self.leaf_nodes +=1
                return (-WIN_SCORE - depth if current_player == root_player
                        else WIN_SCORE + depth)
            if not get_valid_moves(board, reserves, 3 - current_player, ALLOW_MOVES):
                return 0
            return self.minimax(board, reserves, max(0, depth - 1), alpha, beta,
                                3 - current_player, root_player, ply + 1)
        if depth == 0:
            self.leaf_nodes += 1
            return self.evaluate(board, reserves, root_player, 3 - root_player,
                                 current_player)

        key = state_key(board, reserves, current_player)
        moves = self._ordered_moves(board, moves, current_player,
                                    self._preferred.get(key))
        maximizing = current_player == root_player
        value = float("-inf") if maximizing else float("inf")
        best_move = moves[0]
        for move in moves:
            self._check_time()
            child_board, child_reserves = copy_state(board, reserves)
            execute_move(child_board, child_reserves, current_player, move, ALLOW_MOVES)
            score = self.minimax(child_board, child_reserves, depth - 1,
                                 alpha, beta, 3 - current_player, root_player, ply + 1)
            if (maximizing and score > value) or (not maximizing and score < value):
                value, best_move = score, move
            if maximizing:
                alpha = max(alpha, value)
            else:
                beta = min(beta, value)
            if alpha >= beta:
                preferred = self._preferred.get(key)
                if move == preferred:
                    self.preferred_cutoffs += 1
                self.cutoffs += 1
                
                break
        # These are move-order hints only, never cached score bounds.
        if len(self._preferred) < 10000:
            self._preferred[key] = best_move
        return value

    def _search_root(self, board, reserves, player, moves, depth, ply):
        alpha = float("-inf")
        best_move = moves[0]
        scored_moves = []
        for i, move in enumerate(moves):
            self._check_time()
            child_board, child_reserves = copy_state(board, reserves)
            execute_move(child_board, child_reserves, player, move, ALLOW_MOVES)
            score = self.minimax(child_board, child_reserves, depth - 1,
                                 alpha, float("inf"), 3 - player, player, ply + 1)
            scored_moves.append((score, move))
            # Equality can be a fail-low bound, not an exact tie. Keep the
            # incumbent unless a move strictly improves its established value.
            if score > alpha:
                alpha, best_move = score, move
            if alpha >= WIN_SCORE + depth - 1:
                break  # immediate win: no alternative can score higher
        scored_moves.sort(key=lambda item: item[0], reverse=True)
        ordered = [move for _, move in scored_moves]
        ordered.extend(move for move in moves if move not in ordered)
        return best_move, alpha, ordered

    def step(self, board, reserves, player, opponent):
        """Search progressively deeper and return the last finished result."""
        start = time.perf_counter()
        self._deadline = start + max(0.0, STEP_TIME_LIMIT - TIME_MARGIN)
        
        self.completed_depth = 0
        self.timed_out = False
        self.last_score = None
        self._preferred = {}
        self.eval_cache.clear()
        
        
        # With board moves enabled, the framework calls us on every turn.
        # The placement-only variant ends before the 100-ply cap matters.
        ply = 2 * self.turns + player - 1 if ALLOW_MOVES else 0
        self.turns += 1
        moves = get_valid_moves(board, reserves, player, ALLOW_MOVES)
        root_moves = len(moves)
        best_move = moves[0]  # the framework calls step only with legal moves
        try:
            for depth in range(1, MAX_DEPTH + 1):
                self.nodes = 0
                self.leaf_nodes = 0
                self.cutoffs = 0
                self.preferred_cutoffs = 0
                self.eval_cache_hits = 0
                move, score, ordered = self._search_root(
                    board, reserves, player, moves, depth, ply)
                # Commit only a complete iteration. A timeout cannot replace it
                # with an unfair comparison of partially explored candidates.
                
                # Find the 10 best moves and only explore these moves for the next level
                # ordered = ordered[:10]
                best_move, moves = move, ordered

                ## add statistics 
                self.completed_depth = depth
                self.last_score = score
                self.last_breadth = len(moves)
                owners, _ = top_view(board)
                obs = np.argwhere(owners == OBSTACLE)
                self.obstacle_pos = tuple(obs[0])
                

                #uncomment for move statistics
                #print(len(moves))
                #print(
                    #f"Player {player}: depth={self.completed_depth}, "
                    #f"score={self.last_score}, "
                    #f"nodes={self.nodes}, "
                    #f"cutoffs={self.cutoffs}, "
                    #f"cache_eval_hits={(self.eval_cache_hits)}, "
                    #)
                
                if abs(score) >= WIN_SCORE:
                    break
        except SearchTimeout:
            self.timed_out = True
        self.last_step_seconds = time.perf_counter() - start
        #print(f"time={self.last_step_seconds:.3f}s, ")
        

        self.stats.append({
            "obstacle_row": self.obstacle_pos[0],
            "obstacle_col": self.obstacle_pos[1],

            "turn": self.turns,
            "ply": ply,
            "player": player,
            "agent": self.name,

            "last_depth_completed": self.completed_depth,
            "root_moves" : root_moves,

            "nodes (last completed depth)": self.nodes,
            "leaf_nodes (last completed depth)": self.leaf_nodes,

            "cutoffs (last completed depth)": self.cutoffs,
            "preferred_cutoffs (last completed depth)": self.preferred_cutoffs,
            "cache_hits (last completed depth)": self.eval_cache_hits,

            "big_reserve": reserves[player][LARGE],
            "medium_reserve": reserves[player][MEDIUM],
            "small_reserve": reserves[player][SMALL],

            "score": self.last_score,
            "move_time": self.last_step_seconds,
            "timed_out": self.timed_out
        })
        
        return best_move