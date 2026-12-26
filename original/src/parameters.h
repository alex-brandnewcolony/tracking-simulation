// define physical constants

#define SpeedOfLight 299792458.
#define ElectronMass (511*keV)
#define ElectronRadius 2.8179409e-15
#define Cq 3.832e-13
#define Cg (8.846e-5/pow(GeV,3))
#define pi 3.1415926535
#define keV 1.0e3
#define MeV 1.0e6
#define GeV 1.0e9
#define MHz 1.0e6
#define metre 1.0

// define random number generator parameters

#define IA 16807
#define IM 2147483647
#define AM (1.0/IM)
#define IQ 127773
#define IR 2836
#define MASK 123459876

// define histogram bins, horizontal/vertical blocksizes, integration resolution. These should be okay for the timebeing.

#define NUM_BINS 256
#define HORIZONTAL_BLOCK_SIZE 512
#define VERTICAL_BLOCK_SIZE particle_size/HORIZONTAL_BLOCK_SIZE
#define INTEGRATION_STEPS 5300

// define simulation parameters as needed

#define ndiv 12
#define ring_circumference 6476.440
#define num_bpms 690
#define wake_multiplier 1
#define iterations 12000
#define histo_size 150
#define particle_size 65536
