import random
from collections import Counter

class PokerProbability:
    @staticmethod
    def calculate_win_probability(my_hand, table_cards=[], known_opponent_hands=[], simulations=2000):
        """Stable probability calculation considering all known cards"""
        if len(my_hand) != 2:
            return 0.0

        # Create deck
        ranks = ['2', '3', '4', '5', '6', '7', '8', '9', '10', 'J', 'Q', 'K', 'A']
        suits = ['H', 'D', 'C', 'S']
        full_deck = [r + s for r in ranks for s in suits]

        # Remove all known cards
        known_cards = my_hand + table_cards
        for hand in known_opponent_hands:
            known_cards.extend(hand)
        remaining_deck = [card for card in full_deck if card not in known_cards]

        if not remaining_deck:
            return 0.0

        wins = 0
        ties = 0

        for _ in range(simulations):
            random.shuffle(remaining_deck)
            deck_idx = 0

            # Complete table
            needed_table = 5 - len(table_cards)
            current_table = table_cards + remaining_deck[deck_idx:deck_idx+needed_table]
            deck_idx += needed_table

            # Generate random opponents for non-locked players
            num_opponents = max(1, 1 - len(known_opponent_hands))
            random_opponents = []
            for _ in range(num_opponents):
                if deck_idx + 2 <= len(remaining_deck):
                    random_opponents.append(remaining_deck[deck_idx:deck_idx+2])
                    deck_idx += 2

            # Evaluate all hands
            my_strength = PokerProbability.evaluate_hand(my_hand + current_table)
            opponent_strengths = [PokerProbability.evaluate_hand(hand + current_table) 
                                 for hand in known_opponent_hands + random_opponents]

            # Count wins/ties
            if all(my_strength > strength for strength in opponent_strengths):
                wins += 1
            elif any(my_strength == strength for strength in opponent_strengths):
                ties += 1

        win_rate = (wins + ties/2) / simulations * 100
        return max(0, min(100, win_rate))  # Clamp between 0-100

    @staticmethod
    def get_possible_hands(cards):
        """Comprehensive hand potential analysis"""
        if len(cards) < 2:
            return {}

        # Convert cards to numerical values
        values = []
        suits = []
        value_counts = Counter()
        suit_counts = Counter()

        for card in cards:
            rank = card[:-1]
            suit = card[-1]

            if rank == 'A': num = 14
            elif rank == 'K': num = 13
            elif rank == 'Q': num = 12
            elif rank == 'J': num = 11
            elif rank == '10': num = 10
            else: num = int(rank)

            values.append(num)
            suits.append(suit)
            value_counts[num] += 1
            suit_counts[suit] += 1

        results = {
            "Current Hand": PokerProbability._get_current_hand_name(cards),
            "Flush Potential": PokerProbability._analyze_flush(suit_counts),
            "Straight Potential": PokerProbability._analyze_straight(values),
            "Set Potential": PokerProbability._analyze_sets(value_counts)
        }

        # Filter out empty results
        return {k: v for k, v in results.items() if v}

    @staticmethod
    def _get_current_hand_name(cards):
        """Get name of best possible hand with current cards"""
        if len(cards) < 5:
            return f"Building... ({len(cards)} cards)"
        strength = PokerProbability.evaluate_hand(cards)
        hand_names = {
            10: "Royal Flush",
            9: "Straight Flush",
            8: "Four of a Kind",
            7: "Full House",
            6: "Flush",
            5: "Straight",
            4: "Three of a Kind",
            3: "Two Pair",
            2: "Pair",
            1: "High Card"
        }
        return hand_names.get(strength, "Unknown")

    @staticmethod
    def _analyze_flush(suit_counts):
        """Detailed flush analysis"""
        max_suit, max_count = suit_counts.most_common(1)[0]
        if max_count >= 5:
            return f"Made Flush ({max_suit})"
        elif max_count == 4:
            return f"Flush Draw: Needs 1 {max_suit} (9 outs)"
        elif max_count == 3:
            return f"Potential Flush: Needs 2 {max_suit}"
        return None

    @staticmethod
    def _analyze_straight(values):
        """Detailed straight analysis"""
        unique = sorted(list(set(values)))
        
        # Check for made straight
        if len(unique) >= 5:
            for i in range(len(unique) - 4):
                if unique[i+4] - unique[i] == 4:
                    return "Made Straight"
        
        # Check for draws
        if len(unique) >= 4:
            # Open-ended straight draw
            for i in range(len(unique) - 3):
                if unique[i+3] - unique[i] == 3:
                    return "Open-Ended Straight Draw (8 outs)"
            
            # Gutshot straight draw
            for i in range(len(unique) - 3):
                if unique[i+3] - unique[i] == 4:
                    return "Gutshot Straight Draw (4 outs)"
        return None

    @staticmethod
    def _analyze_sets(value_counts):
        """Detailed set/pair analysis"""
        counts = sorted(value_counts.values(), reverse=True)
        
        if counts[0] >= 4:
            return "Made Four of a Kind"
        elif counts[0] == 3:
            if counts[1] >= 2:
                return "Made Full House"
            return "Made Three of a Kind"
        elif counts[0] == 2:
            pair_count = list(value_counts.values()).count(2)
            if pair_count >= 2:
                return f"Made Two Pair ({pair_count} pairs)"
            return "Made Pair"
        return "High Card (No Made Pairs)"

    @staticmethod
    def evaluate_hand(cards):
        """Optimized hand evaluation"""
        if len(cards) < 5:
            return 0

        values = []
        suits = []
        value_counts = Counter()
        suit_counts = Counter()

        for card in cards:
            rank = card[:-1]
            suit = card[-1]

            if rank == 'A': num = 14
            elif rank == 'K': num = 13
            elif rank == 'Q': num = 12
            elif rank == 'J': num = 11
            elif rank == '10': num = 10
            else: num = int(rank)

            values.append(num)
            suits.append(suit)
            value_counts[num] += 1
            suit_counts[suit] += 1

        is_flush = max(suit_counts.values()) >= 5
        is_straight = PokerProbability._is_straight(values)

        if is_flush and is_straight:
            return 10 if max(values) == 14 and min(values) == 10 else 9
        elif max(value_counts.values()) == 4:
            return 8
        elif sorted(value_counts.values()) in [[2,3], [3,2]]:
            return 7
        elif is_flush:
            return 6
        elif is_straight:
            return 5
        elif max(value_counts.values()) == 3:
            return 4
        elif list(value_counts.values()).count(2) >= 2:
            return 3
        elif max(value_counts.values()) == 2:
            return 2
        return 1

    @staticmethod
    def _is_straight(values):
        """Check for straight"""
        unique = sorted(list(set(values)))
        if len(unique) < 5:
            return False

        # Normal straight
        for i in range(len(unique) - 4):
            if unique[i+4] - unique[i] == 4:
                return True

        # Ace-low straight
        if set([14, 2, 3, 4, 5]).issubset(set(values)):
            return True

        return False