import torch
from diffusers import StableDiffusionPipeline, DPMSolverMultistepScheduler
from torch.amp import autocast  # Correct import for autocast
import os
import random

# Load the stable diffusion model with higher precision if needed
model_id = "CompVis/stable-diffusion-v1-4"
device = "cuda" if torch.cuda.is_available() else "cpu"
precision = torch.float32 if device == "cuda" else torch.float16  # Use FP32 for better quality if available
pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=precision).to(device)
pipe.scheduler = DPMSolverMultistepScheduler.from_config(pipe.scheduler.config)

# Output folder to store images
output_folder = os.path.join("C:/Users/PREM KUMAR/Downloads", "advanced_generated_nft_images")
os.makedirs(output_folder, exist_ok=True)

# Expanded prompt categories for more unique combinations
colors = ['red', 'blue', 'green', 'yellow', 'purple', 'pink', 'orange', 'black', 'white', 'silver', 'gold']
styles = ['abstract', 'minimalistic', 'surreal', 'vintage', 'futuristic', 'pop art', 'cyberpunk', 'glitch', 'anime']
themes = ['space', 'fantasy', 'nature', 'technology', 'mythology', 'urban', 'ocean', 'alien worlds', 'retro']
moods = ['calm', 'energetic', 'mysterious', 'melancholic', 'vibrant', 'dreamy', 'dark', 'bright', 'serene']
environments = ['forest', 'desert', 'ocean', 'mountain', 'space', 'rainbow sky', 'jungle', 'cityscape', 'cyberpunk city', 'alien planet']
actions = ['flying', 'sitting', 'running', 'swimming', 'glowing', 'dancing', 'singing', 'jumping', 'roaring', 'meditating']
adjectives = ['colorful', 'glowing', 'mystical', 'fantasy', 'futuristic', 'celestial', 'golden', 'magical', 'ethereal', 'steampunk', 'neon']
textures = ['feathered', 'scaly', 'metallic', 'liquid', 'crystal', 'glass-like', 'silky', 'smooth', 'rough']
lighting = ['sunset', 'moonlight', 'dawn', 'neon lights', 'backlit', 'soft lighting', 'dramatic shadows', 'glowing from within']

# Expanded subjects list including various types of characters
subjects = [
    "bird", "lion", "cat", "dragon", "unicorn", "wolf", "elephant", "fish", "tiger", "phoenix", "butterfly",  # Animals and mythical creatures
    "human", "alien", "robot", "mermaid", "god", "goddess", "cyborg", "pirate", "knight", "samurai",  # Humans and imaginary characters
    "octopus", "shark", "whale", "dolphin", "sea turtle",  # Ocean animals
    "spaceship", "race car", "fighter jet", "motorcycle", "hovercraft",  # Vehicles and pilots
    "griffin", "minotaur", "hydra", "centaur", "fairy",  # Mythical creatures
    "dinosaur", "pegasus", "kraken", "alien warrior", "elf", "dwarf", "vampire", "werewolf", "ghost", "skeleton",  # More creatures
    "zombie", "witch", "wizard", "angel", "demon", "cyclops", "sphinx", "anubis", "thor", "valkyrie",  # Mythological beings
    "medusa", "gorgon", "siren", "gargoyle", "bigfoot", "yeti", "loch ness monster", "chimera", "basilisk", "genie",  # Legendary creatures
    "witch doctor", "ninja", "archer", "gladiator", "viking", "spartan", "roman soldier", "pharaoh", "king", "queen",  # Historical figures
    "knight templar", "musketeer", "highlander", "samurai lord", "shaolin monk", "geisha", "ronin", "spartan warrior", "archangel", "moon warrior",  # Warriors and figures
    "sun god", "dark elf", "high elf", "battle mage", "time traveler", "shape-shifter", "shadow assassin", "battle droid", "mech pilot", "alien queen",  # Sci-fi and fantasy
    "galactic emperor", "rebel fighter", "space marine", "bounty hunter", "tribal warrior", "witch hunter", "cyber samurai", "space pirate", "space adventurer", "alien explorer",  # Space-related figures
    "galactic knight", "cosmic entity", "space biker", "moon miner", "cosmic traveler", "exoplanet colonist", "meteor rider", "asteroid miner", "solar surfer", "space ranger",  # Sci-fi explorers
    "moon guardian", "stellar pilot", "space mechanic", "terraformer", "nebula hunter", "space trader", "galactic nomad", "interstellar architect", "alien cartographer", "lunar explorer",  # Cosmic professions
    "solar sailor", "cosmic artist", "starship captain", "galactic botanist", "planetary scientist", "time wizard", "technomancer", "cyber wizard", "arcane engineer", "ethermage",  # Magic and sci-fi hybrid roles
    "warp traveler", "quantum scientist", "reality bender", "astral traveler", "void walker", "dimensional wanderer", "chronomancer", "stargazer", "cosmic alchemist", "temporal guardian",  # Time and space travelers
    "dream weaver", "nightmare bringer", "astral phantom", "cosmic guardian", "star sorcerer", "sky pirate", "astronaut", "deep space explorer", "planetary defender", "alien scout",  # Guardians and protectors
    "star gazer", "space drone", "lunar captain", "orbital soldier", "alien diplomat", "solar commander", "space miner", "starship mechanic", "nebula pilot", "supernova hunter",  # Cosmic warriors and leaders
    "quantum jumper", "space barbarian", "cosmic raider", "asteroid pirate", "star nomad", "asteroid hunter", "solar explorer", "stellar scout", "celestial knight", "moon samurai",  # Nomads and warriors
    "planetary monk", "space monk", "celestial sorcerer", "meteor knight", "comet rider", "solar priest", "nebula shaman", "star druid", "galactic sorceress", "cosmic samurai",  # Mystics and warriors
    "space dragon", "galactic beast", "alien king", "intergalactic warlord", "space deity", "celestial monarch", "astral king", "galactic emperor", "star queen", "celestial empress",  # Kings, queens, and deities
    "moon princess", "space knight", "solar hero", "cosmic prince", "galactic general", "star archer", "lunar warrior", "meteor guardian", "comet samurai", "nebula soldier",  # Heroic figures
    "space guardian", "astral assassin", "celestial monk", "cosmic defender", "alien healer", "solar protector", "galactic enforcer", "nebula ninja", "stellar mage", "celestial wizard",  # Guardians and warriors
    "void knight", "space ghost", "cosmic phantom", "star ranger", "planet hunter", "meteor mage", "celestial champion", "space captain", "astral mechanic", "stellar engineer",  # Mystical engineers and knights
    "galactic navigator", "cosmic explorer", "space viking", "solar raider", "comet sorcerer", "celestial guardian", "meteor sorcerer", "astral knight", "stellar wizard", "void sorcerer",  # Space explorers and mystics
    "solar knight", "nebula rider", "star protector", "cosmic raider", "planetary samurai", "astral explorer", "celestial engineer", "quantum sorcerer", "galactic adventurer", "space architect",  # Cosmic architects
    "void adventurer", "comet commander", "star wanderer", "cosmic archer", "planetary explorer", "astral traveler", "celestial nomad", "quantum engineer", "stellar guardian", "space scientist",  # Scientists and engineers
    "planetary guardian", "galactic sorcerer", "astral commander", "nebula guardian", "cosmic scientist", "stellar explorer", "quantum sorceress", "star rider", "solar guardian", "celestial sorceress",  # Guardians and sorcerers
    "galactic healer", "nebula commander", "star pilot", "stellar sorcerer", "celestial sorcerer", "quantum pilot", "cosmic engineer", "star commander", "planetary pilot", "galactic scientist",  # Space and cosmic warriors
    "cosmic architect", "astral warrior", "stellar raider", "nebula explorer", "comet explorer", "quantum nomad", "cosmic nomad", "galactic adventurer", "nebula traveler", "stellar traveler",  # Adventurers
    "astral architect", "quantum engineer", "space nomad", "celestial sorcerer", "star adventurer", "planetary sorcerer", "cosmic guardian", "galactic sorcerer", "quantum traveler", "void wanderer",  # Nomads and travelers
    "star traveler", "solar sorcerer", "celestial traveler", "quantum explorer", "astral traveler", "stellar nomad", "void explorer", "planetary traveler", "space wanderer", "cosmic traveler",  # Cosmic adventurers
    "star architect", "astral architect", "stellar guardian", "galactic explorer", "planetary nomad", "space raider", "void nomad", "quantum adventurer", "celestial adventurer", "solar adventurer",  # Space and quantum explorers
    "astral wanderer", "comet nomad", "star guardian", "galactic nomad", "solar nomad", "nebula adventurer", "stellar adventurer", "void traveler", "cosmic adventurer", "star traveler",  # Cosmic wanderers and heroes
    "astral sorcerer", "celestial guardian", "quantum sorcerer", "solar guardian", "void sorcerer", "cosmic nomad", "stellar traveler", "galactic adventurer", "planetary guardian", "astral nomad",  # Sorcerers and guardians
    "void nomad", "quantum adventurer", "solar nomad", "celestial nomad", "stellar guardian", "galactic guardian", "space traveler", "nebula nomad", "planetary nomad", "solar adventurer",  # Space travelers and explorers
    "stellar explorer", "galactic guardian", "void traveler", "astral wanderer", "comet explorer", "planetary warrior", "nebula traveler", "cosmic knight", "void raider", "space scientist"  # Cosmic scientists and adventurers
]


# Negative prompts to avoid undesired features
negative_prompts = [
    "blurry", "low quality", "distorted", "text", "grainy", "poor lighting", "oversaturated", "watermark"
]

# Function to generate prompts
def generate_advanced_prompts(num_prompts):
    prompts = []
    for _ in range(num_prompts):
        color = random.choice(colors)
        style = random.choice(styles)
        theme = random.choice(themes)
        mood = random.choice(moods)
        environment = random.choice(environments)
        action = random.choice(actions)
        adjective = random.choice(adjectives)
        texture = random.choice(textures)
        lighting_condition = random.choice(lighting)
        subject = random.choice(subjects)

        # Combine into a single prompt
        prompt = (f"A highly detailed, {adjective}, {color} {subject} in a {style} style, with a {texture} texture. "
                  f"The scene shows the {subject} {action} in a {theme}-themed {environment}, illuminated by {lighting_condition}, "
                  f"and exudes a {mood} mood.")
        prompts.append(prompt)
    return prompts

# Generate 100 detailed random prompts
prompts = generate_advanced_prompts(100)

# Customizable parameters
num_inference_steps = 50  # Higher steps for more refined output
guidance_scale = 7.5      # Higher guidance scale leads to more adherence to the prompt
image_size = (768, 768)   # Higher resolution images for more detail

# Generate and save images
for idx, prompt in enumerate(prompts):
    with autocast(device_type='cuda'):  # Correct autocast usage
        # Generate image with added negative prompt and guidance
        image = pipe(
            prompt, 
            num_inference_steps=num_inference_steps, 
            guidance_scale=guidance_scale,
            negative_prompt=random.choice(negative_prompts),  # Randomize negative prompt to avoid undesirable traits
            height=image_size[0],
            width=image_size[1],
            clean_up_tokenization_spaces=True  # Fix FutureWarning
        ).images[0]

    # Save each image with a unique filename
    image_path = os.path.join(output_folder, f"advanced_nft_image_{idx+1}.png")
    image.save(image_path)
    print(f"Image {idx+1}/100 saved: {image_path}")
