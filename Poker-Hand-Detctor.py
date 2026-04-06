from ultralytics import YOLO
import cv2
import cvzone
import math
import PokerHandFunction
from PokerProbability import PokerProbability
from collections import defaultdict, deque

# Initialize webcam
cap = cv2.VideoCapture(1)
cap.set(3, 1280)
cap.set(4, 720)

# Load YOLO model
model = YOLO("playingCards.pt")

# Card class names
classNames = ['10C', '10D', '10H', '10S',
              '2C', '2D', '2H', '2S',
              '3C', '3D', '3H', '3S',
              '4C', '4D', '4H', '4S',
              '5C', '5D', '5H', '5S',
              '6C', '6D', '6H', '6S',
              '7C', '7D', '7H', '7S',
              '8C', '8D', '8H', '8S',
              '9C', '9D', '9H', '9S',
              'AC', 'AD', 'AH', 'AS',
              'JC', 'JD', 'JH', 'JS',
              'KC', 'KD', 'KH', 'KS',
              'QC', 'QD', 'QH', 'QS']

# Game state
game_state = {
    'my_hand': [],
    'my_hand_locked': False,
    'opponents': defaultdict(lambda: {'cards': [], 'locked': False}),
    'table_cards': [],
    'table_locked': False,
    'win_prob': 0.0,
    'current_hand_type': None,
    'hand_potential': {},
    'active_opponent': None
}

def update_probability():
    if len(game_state['my_hand']) != 2:
        return 0.0
    
    # Get locked opponents with complete hands
    active_opponents = [opp['cards'] for opp in game_state['opponents'].values() 
                      if opp['locked'] and len(opp['cards']) == 2]
    
    return PokerProbability.calculate_win_probability(
        my_hand=game_state['my_hand'],
        table_cards=game_state['table_cards'],
        known_opponent_hands=active_opponents,
        simulations=2000
    )

def update_hand_potential():
    if game_state['my_hand'] and game_state['table_cards']:
        all_cards = game_state['my_hand'] + game_state['table_cards']
        game_state['hand_potential'] = PokerProbability.get_possible_hands(all_cards)
        
        # Update current hand type if we have 5+ cards
        if len(all_cards) >= 5:
            game_state['current_hand_type'] = game_state['hand_potential'].get("Current Hand", None)

def process_frame(img):
    results = model(img, stream=True)
    current_cards = []
    
    for r in results:
        boxes = r.boxes
        for box in boxes:
            x1, y1, x2, y2 = box.xyxy[0]
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            conf = math.ceil((box.conf[0] * 100)) / 100
            if conf > 0.5:
                cls = int(box.cls[0])
                card_name = classNames[cls]
                center_x = (x1 + x2) // 2
                center_y = (y1 + y2) // 2
                current_cards.append((card_name, (center_x, center_y)))
                cvzone.cornerRect(img, (x1, y1, x2-x1, y2-y1))
                cvzone.putTextRect(img, f'{card_name} {conf}', (x1, max(35, y1)),
                                 scale=1, thickness=1, colorT=(0,0,0), colorR=(255,255,255))
    return current_cards

def classify_cards(current_cards, img_width):
    my_hand = []
    table_cards = []
    opponent_cards = []
    
    for card, (x, y) in current_cards:
        if x < img_width//3:
            my_hand.append(card)
        elif x < 2*img_width//3:
            table_cards.append(card)
        else:
            opponent_cards.append((card, y))
    
    # Group opponents by vertical position
    opponent_groups = defaultdict(list)
    for card, y in opponent_cards:
        group_id = f"opp_{y//120}"  # Group every 120px vertically
        opponent_groups[group_id].append(card)
    
    return my_hand, opponent_groups, table_cards

def display_info(img):
    y_pos = 50
    
    # Player hand
    cvzone.putTextRect(img, f"My Hand: {', '.join(game_state['my_hand'])} {'(LOCKED)' if game_state['my_hand_locked'] else ''}", 
                      (50, y_pos), scale=1, thickness=2, 
                      colorT=(0,0,0), colorR=(0,255,0) if game_state['my_hand_locked'] else (255,255,255))
    y_pos += 40
    
    # Opponent hands
    for i, (opp_id, data) in enumerate(list(game_state['opponents'].items())[:6]):
        cards = data['cards']
        if cards:
            locked = data['locked']
            cvzone.putTextRect(img, f"Opponent {i+1}: {', '.join(cards)} {'(LOCKED)' if locked else ''}", 
                              (50, y_pos), scale=1, thickness=2,
                              colorT=(0,0,0), colorR=(0,255,0) if locked else (255,255,255))
            y_pos += 40
    
    # Table cards
    cvzone.putTextRect(img, f"Table: {', '.join(game_state['table_cards'])} {'(LOCKED)' if game_state['table_locked'] else ''}", 
                      (50, y_pos), scale=1, thickness=2,
                      colorT=(0,0,0), colorR=(0,255,0) if game_state['table_locked'] else (255,255,255))
    y_pos += 40
    
    # Current best hand
    if game_state['current_hand_type']:
        cvzone.putTextRect(img, f"Best Hand: {game_state['current_hand_type']}", (img.shape[1]//2-200, 50), 
                          scale=2, thickness=3, colorT=(0,0,0), colorR=(0,200,255))
    
    # Win probability
    if game_state['win_prob'] > 0:
        cvzone.putTextRect(img, f"Win Probability: {game_state['win_prob']:.1f}%", (50, y_pos), 
                          scale=2, thickness=3, colorT=(0,0,0), colorR=(0,255,0))
        y_pos += 60
    
    # Hand potential analysis
    if game_state['hand_potential']:
        cvzone.putTextRect(img, "Hand Potential:", (50, y_pos), 
                         scale=1, thickness=2, colorT=(0,0,0), colorR=(255,255,255))
        y_pos += 30
        
        for potential, info in game_state['hand_potential'].items():
            if potential != "Current Hand" and info:
                cvzone.putTextRect(img, f"{potential}: {info}", (70, y_pos), 
                                 scale=0.9, thickness=1, colorT=(0,0,0), colorR=(200,200,255))
                y_pos += 30
    
    # Controls
    controls = [
        "M = Lock My Hand",
        "1-6 = Lock Opponent",
        "T = Lock Table",
        "C = Clear All",
        "Q = Quit"
    ]
    for i, control in enumerate(controls):
        cvzone.putTextRect(img, control, (img.shape[1]-200, 50 + i*30), 
                          scale=0.8, thickness=1, colorT=(0,0,0), colorR=(255,255,0))

# Main loop
while True:
    success, img = cap.read()
    if not success:
        break
    
    # Process frame
    current_cards = process_frame(img)
    
    # Classify cards
    my_hand, opponent_groups, table_cards = classify_cards(current_cards, img.shape[1])
    
    # Update game state (only unlocked components)
    if not game_state['my_hand_locked']:
        game_state['my_hand'] = sorted(list(set(my_hand)))
    
    for opp_id, cards in opponent_groups.items():
        if len(cards) >= 2:  # Only consider if we see at least 2 cards
            if not game_state['opponents'][opp_id]['locked']:
                game_state['opponents'][opp_id]['cards'] = sorted(list(set(cards))[:2])
            game_state['active_opponent'] = opp_id
    
    if not game_state['table_locked']:
        game_state['table_cards'] = sorted(list(set(table_cards)))
    
    # Update hand analysis
    update_hand_potential()
    
    # Update probability
    if game_state['my_hand_locked'] or any(opp['locked'] for opp in game_state['opponents'].values()) or game_state['table_locked']:
        game_state['win_prob'] = update_probability()
    
    # Display
    display_info(img)
    
    # Key handling
    key = cv2.waitKey(1) & 0xFF
    if key == ord('m'):
        game_state['my_hand_locked'] = not game_state['my_hand_locked']
    elif ord('1') <= key <= ord('6'):
        opp_num = key - ord('1')
        opp_list = list(game_state['opponents'].keys())
        if opp_num < len(opp_list):
            opp_id = opp_list[opp_num]
            game_state['opponents'][opp_id]['locked'] = not game_state['opponents'][opp_id]['locked']
    elif key == ord('t'):
        game_state['table_locked'] = not game_state['table_locked']
    elif key == ord('c'):
        # Reset all
        game_state = {
            'my_hand': [], 'my_hand_locked': False,
            'opponents': defaultdict(lambda: {'cards': [], 'locked': False}),
            'table_cards': [], 'table_locked': False,
            'win_prob': 0.0, 'current_hand_type': None,
            'hand_potential': {}, 'active_opponent': None
        }
    elif key == ord('q'):
        break

    cv2.imshow("Poker Hand Detector", img)

cap.release()
cv2.destroyAllWindows()