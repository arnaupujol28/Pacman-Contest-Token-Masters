# my_team.py
# ---------------
# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes. The Pacman AI projects were developed at UC Berkeley, primarily by
# John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# For more info, see http://inst.eecs.berkeley.edu/~cs188/sp09/pacman.html
#
# Agent per al Final Lab Project (Pacman Contest), 24304 Artificial Intelligence.
#
# Idea general: dos agents reflexos (vegeu teoria 7: "un agent RL és un agent
# reflex") que trien l'acció que maximitza una funció d'avaluació lineal
#     V(s, a) = sum_i w_i * f_i(s')
# on s' és l'estat successor (teoria 5: funcions d'avaluació com les de DeepBlue).
# Les distàncies són distàncies reals dins el laberint, que el framework
# precalcula amb BFS durant els 15 segons inicials (register_initial_state).
#   - OffensiveAgent: menja menjar del rival, fuig dels fantasmes i torna a casa
#     a dipositar quan porta prou menjar.
#   - DefensiveAgent: es queda al nostre camp, persegueix els invasors visibles
#     i, si no en veu cap, va on ha desaparegut menjar o patrulla la frontera.

import random

import contest.util as util
from contest.capture_agents import CaptureAgent
from contest.game import Directions
from contest.util import nearest_point


#################
# Team creation #
#################

def create_team(first_index, second_index, is_red,
                first='OffensiveAgent', second='DefensiveAgent', num_training=0):
    """
    Retorna els dos agents de l'equip. El framework passa els índexs
    (parells per al vermell, senars per al blau) i si som l'equip vermell.
    """
    return [eval(first)(first_index), eval(second)(second_index)]


##########
# Agents #
##########

# Constants del disseny (fàcils d'ajustar)
GHOST_DANGER_RADIUS = 5     # a partir d'aquesta distància un fantasma ja no preocupa
CARRY_LIMIT = 5             # amb aquest menjar a sobre, l'atacant torna a casa
SAFE_SCARED_TIME = 5        # un fantasma amb més temps d'"scared" que això no fa por
RETURN_TIME_MARGIN = 20     # marge de seguretat per tornar abans que s'acabi el temps


class BaseAgent(CaptureAgent):
    """
    Classe base: tria l'acció amb millor avaluació lineal (característiques x pesos).
    Les subclasses només han de definir get_features i get_weights.
    """

    def register_initial_state(self, game_state):
        # El pare calcula totes les distàncies del laberint (BFS) i ens diu l'equip.
        CaptureAgent.register_initial_state(self, game_state)
        self.start = game_state.get_agent_position(self.index)
        self.boundary = self.compute_boundary(game_state)

    def compute_boundary(self, game_state):
        """
        Caselles lliures de la columna frontera del NOSTRE camp. Arribar a
        qualsevol d'elles vol dir que l'atacant ja ha dipositat el menjar.
        """
        walls = game_state.get_walls()
        mid = walls.width // 2
        x = mid - 1 if self.red else mid
        return [(x, y) for y in range(walls.height) if not walls[x][y]]

    # ---------------- selecció d'acció ----------------

    def choose_action(self, game_state):
        """
        Avalua cada acció legal i en tria una de les millors (desempat aleatori,
        com a Q-learning). Només mirem un pas endavant, així que és molt ràpid.
        """
        actions = game_state.get_legal_actions(self.index)
        values = [self.evaluate(game_state, a) for a in actions]
        best_value = max(values)
        best_actions = [a for a, v in zip(actions, values) if v == best_value]
        return random.choice(best_actions)

    def evaluate(self, game_state, action):
        """Combinació lineal de característiques i pesos."""
        features = self.get_features(game_state, action)
        weights = self.get_weights(game_state, action)
        return features * weights

    def get_successor(self, game_state, action):
        """
        Estat resultant de fer 'action'. Si l'agent queda a mitja casella,
        es repeteix l'acció (igual que al baseline).
        """
        successor = game_state.generate_successor(self.index, action)
        pos = successor.get_agent_state(self.index).get_position()
        if pos != nearest_point(pos):
            return successor.generate_successor(self.index, action)
        return successor

    # ---------------- utilitats compartides ----------------

    def distance_to_home(self, pos):
        """Distància mínima (en el laberint) fins a la frontera del nostre camp."""
        return min(self.get_maze_distance(pos, b) for b in self.boundary)

    def visible_enemies(self, game_state):
        """Estats dels rivals que podem veure (a distància <= 5 d'algú de l'equip)."""
        enemies = [game_state.get_agent_state(i) for i in self.get_opponents(game_state)]
        return [e for e in enemies if e.get_position() is not None]

    def add_movement_features(self, features, game_state, action):
        """Penalitza quedar-se quiet i fer marxa enrere (evita oscil·lacions)."""
        if action == Directions.STOP:
            features['stop'] = 1
        rev = Directions.REVERSE[game_state.get_agent_state(self.index).configuration.direction]
        if action == rev:
            features['reverse'] = 1


class OffensiveAgent(BaseAgent):
    """
    Atacant. Característiques:
      - score:            puntuació del joc (premia dipositar menjar a casa)
      - food_left:        menjar rival que queda (menjar-ne és bo)
      - distance_to_food: distància al menjar més proper
      - distance_home:    distància a casa, només quan toca tornar
      - ghost_danger:     com de prop és un fantasma perillós (només si som Pacman)
      - eaten:            l'acció ens porta a ser menjats (tornem a l'inici)
      - distance_capsule: distància a una càpsula quan hi ha un fantasma a prop
      - distance_entry:   distància a un punt d'entrada alternatiu si ens bloquegen
    """

    def register_initial_state(self, game_state):
        BaseAgent.register_initial_state(self, game_state)
        self.entry = None  # punt de la frontera per on intentarem entrar

    def choose_action(self, game_state):
        self.update_entry(game_state)
        return BaseAgent.choose_action(self, game_state)

    def update_entry(self, game_state):
        """
        Evita quedar bloquejats a la frontera: si som al nostre camp i un
        fantasma rival vigila a prop, triem com a entrada la casella de frontera
        més allunyada d'ell. Quan hi arribem (o ja som al camp rival) l'oblidem.
        """
        my_state = game_state.get_agent_state(self.index)
        my_pos = my_state.get_position()
        if my_state.is_pacman or my_pos == self.entry:
            self.entry = None
            return
        ghosts = [g.get_position() for g in self.visible_enemies(game_state)
                  if not g.is_pacman and g.scared_timer <= SAFE_SCARED_TIME]
        close = [g for g in ghosts if self.get_maze_distance(my_pos, g) <= 3]
        if close and self.entry is None:
            self.entry = max(self.boundary,
                             key=lambda b: min(self.get_maze_distance(b, g) for g in close))

    def get_features(self, game_state, action):
        features = util.Counter()
        successor = self.get_successor(game_state, action)
        my_state = successor.get_agent_state(self.index)
        my_pos = my_state.get_position()
        old_pos = game_state.get_agent_position(self.index)

        food_list = self.get_food(successor).as_list()
        features['score'] = self.get_score(successor)
        features['food_left'] = len(food_list)
        if len(food_list) > 0:
            features['distance_to_food'] = min(self.get_maze_distance(my_pos, f) for f in food_list)

        # Si la posició salta més d'una casella, és que ens han menjat i
        # hem tornat a l'inici: és el pitjor que ens pot passar.
        if self.get_maze_distance(old_pos, my_pos) > 1:
            features['eaten'] = 1

        # Fantasmes rivals perillosos: visibles, al seu camp i no espantats
        # (o amb molt poc temps d'"scared" restant).
        ghosts = [g for g in self.visible_enemies(successor)
                  if not g.is_pacman and g.scared_timer <= SAFE_SCARED_TIME]
        ghost_dist = None
        if ghosts:
            ghost_dist = min(self.get_maze_distance(my_pos, g.get_position()) for g in ghosts)
            # Només preocupa si som Pacman (al camp rival), on ens poden menjar.
            if my_state.is_pacman and ghost_dist <= GHOST_DANGER_RADIUS:
                features['ghost_danger'] = GHOST_DANGER_RADIUS + 1 - ghost_dist

        # Quan hi ha perill, una càpsula espanta els fantasmes durant 40 moviments.
        capsules = self.get_capsules(successor)
        if ghost_dist is not None and ghost_dist <= GHOST_DANGER_RADIUS and capsules:
            features['distance_capsule'] = min(self.get_maze_distance(my_pos, c) for c in capsules)

        # Decidim si cal tornar a casa: portem prou menjar, ens persegueixen
        # amb menjar a sobre, queda poc menjar o s'acaba el temps.
        carrying = game_state.get_agent_state(self.index).num_carrying
        home_dist = self.distance_to_home(my_pos)
        time_left = game_state.data.timeleft // 4  # moviments propis que queden aprox.
        must_return = (carrying >= CARRY_LIMIT
                       or (carrying > 0 and 'ghost_danger' in features)
                       or len(food_list) <= 2
                       or (carrying > 0 and time_left < home_dist + RETURN_TIME_MARGIN))
        if must_return:
            features['distance_home'] = home_dist
            features['distance_to_food'] = 0  # ara el menjar no és la prioritat
        elif self.entry is not None:
            # Ens han bloquejat l'entrada: primer anem a l'entrada alternativa.
            features['distance_entry'] = self.get_maze_distance(my_pos, self.entry)
            features['distance_to_food'] = 0

        self.add_movement_features(features, game_state, action)
        return features

    def get_weights(self, game_state, action):
        return {'score': 100, 'food_left': -100, 'distance_to_food': -2,
                'distance_home': -5, 'ghost_danger': -50, 'eaten': -1000,
                'distance_capsule': -3, 'distance_entry': -5,
                'stop': -100, 'reverse': -2}


class DefensiveAgent(BaseAgent):
    """
    Defensor. Característiques:
      - on_defense:       1 si segueix al nostre camp (fantasma)
      - num_invaders:     invasors visibles (menjar-los en redueix el nombre)
      - invader_distance: distància a l'invasor més proper
      - scared_distance:  quan estem espantats, mantenir-nos a ~2 caselles
      - target_distance:  si no veiem ningú, distància al punt de patrulla
    """

    def register_initial_state(self, game_state):
        BaseAgent.register_initial_state(self, game_state)
        self.target = None  # última posició on sabem que un rival ha menjat

    def choose_action(self, game_state):
        self.update_target(game_state)
        return BaseAgent.choose_action(self, game_state)

    def update_target(self, game_state):
        """
        Si des de l'últim torn ens ha desaparegut menjar, algun invasor és
        allà: hi anem encara que no el vegem.
        """
        previous = self.get_previous_observation()
        if previous is not None:
            before = set(self.get_food_you_are_defending(previous).as_list())
            now = set(self.get_food_you_are_defending(game_state).as_list())
            eaten = list(before - now)
            if eaten:
                self.target = eaten[0]
        my_pos = game_state.get_agent_position(self.index)
        if self.target == my_pos:
            self.target = None  # ja hi som, tornem a patrullar

    def patrol_point(self, game_state):
        """
        Punt de patrulla per defecte: la casella de frontera més propera al
        menjar que defensem (és per on entraran els rivals).
        """
        food = self.get_food_you_are_defending(game_state).as_list()
        if not food:
            return self.boundary[len(self.boundary) // 2]
        return min(self.boundary,
                   key=lambda b: min(self.get_maze_distance(b, f) for f in food))

    def get_features(self, game_state, action):
        features = util.Counter()
        successor = self.get_successor(game_state, action)
        my_state = successor.get_agent_state(self.index)
        my_pos = my_state.get_position()

        features['on_defense'] = 0 if my_state.is_pacman else 1

        invaders = [e for e in self.visible_enemies(successor) if e.is_pacman]
        features['num_invaders'] = len(invaders)
        if invaders:
            dist = min(self.get_maze_distance(my_pos, e.get_position()) for e in invaders)
            if my_state.scared_timer > 0:
                # Espantats: si ens toquen ens mengen, així que ens quedem a
                # prop (per tornar a atacar quan s'acabi l'efecte) però no a sobre.
                features['scared_distance'] = abs(dist - 2)
            else:
                features['invader_distance'] = dist
        else:
            target = self.target if self.target is not None else self.patrol_point(game_state)
            features['target_distance'] = self.get_maze_distance(my_pos, target)

        self.add_movement_features(features, game_state, action)
        return features

    def get_weights(self, game_state, action):
        return {'on_defense': 100, 'num_invaders': -1000, 'invader_distance': -10,
                'scared_distance': -10, 'target_distance': -2,
                'stop': -100, 'reverse': -2}
