"""Labels and audio settings shared by every experiment."""

SPECIES = (
    ("Wood Thrush", "Hylocichla mustelina"),
    ("Northern Cardinal", "Cardinalis cardinalis"),
    ("Tufted Titmouse", "Baeolophus bicolor"),
    ("Red-winged Blackbird", "Agelaius phoeniceus"),
    ("American Crow", "Corvus brachyrhynchos"),
    ("Chipping Sparrow", "Spizella passerina"),
)
NAMES = tuple(common for common, _ in SPECIES)
SCIENTIFIC = tuple(scientific for _, scientific in SPECIES)
GROUP_NAMES = ("Tonal", "Broadband / trilled")
GROUPS = (0, 0, 0, 1, 1, 1)
FOLDS = 5
SR = 24_000
CLIP_SECONDS = 5
SAMPLES = SR * CLIP_SECONDS
FRAME = 600
HOP = 300
MELS = 64
DEFAULT_SEED = 5424
SNRS = (20, 10, 5, 0)
