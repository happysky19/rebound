/**
 * Modification log by Linfel
 * 1.add a 'ReadParticle' struct and a 'transform' function for processing initial
 * frame transformation of input dust particles.
 * 2. turn off force_radiation
 * 3. mass of dust particles are set to 0 for now
 */

/**
 * Dust evolution after DART impact
 *
 * This example shows how to integrate dust particles
 * using the IAS15 integrator with additional forces.
 * The example sets the function pointer `additional_forces`
 * to a function that describes the radiation forces and
 * non-gravitational perturbations of Dimorphos and Didymos.
 *
 * The dust is massless, so Didymos, Dimorphos, the Sun and the Earth are
 * integrated once and tabulated every 600 s, and each dust particle is then
 * integrated on its own against the table, the particles in parallel.
 * 
 * Written by Yun Zhang (2023 May)
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <math.h>
#include <omp.h>
#include "rebound.h"

// define a ReadParticle struct for holding read-in particle data
typedef struct {
	double ID;
	double x, y, z;
	double vx, vy, vz;
	double radius, density;
	double a, e, i, Omega, omega, f;
} ReadParticle;

// math
typedef struct {
	double x;
	double y;
	double z;
} Vector3;

enum {
	IDX_DIDYMOS = 0,
	IDX_DIMORPHOS,
	IDX_SUN,
	IDX_EARTH,
	IDX_FIRST_DUST,
	N_NON_DUST = IDX_FIRST_DUST,
	N_GRAVITY_SOURCES = IDX_SUN + 1
};

double vectorNorm(Vector3 v) {
	return sqrt(v.x * v.x + v.y * v.y + v.z * v.z);
}

// Other function declarations
void transform(ReadParticle *p);
void force_radiation(struct reb_simulation* r);
void heartbeat(struct reb_simulation* r);
void dust_heartbeat(struct reb_simulation* r);
void dust_to_DSB(struct reb_simulation* r);
void build_table(struct reb_simulation* r);
void table_at(const double t0, const double tau, double* b2, double* s);
int by_time(const void* a, const void* b);

// Declare input variable (no const!)
int num_threads = 8;
double Q_pr = 1.0;    // reflectivity coefficient of solar radiation pressure
int integrator_choice = 1; // Default to IAS15
double tmax; // time to end simulation, seconds
double bs_eps = 1.0e-5;    // Default BS tolerance
char fpath[256];// to store input data file path

// Define constants
const double G_const = 6.6743e-11; //  m^3 / kg s^2
const double AU = 1.495978707e11;
const double mass_star = 1.9884e30;
const double radius_star = 6.957e8;
const double mass_system = 5.5e11; // kg
const double sep_system = 1170.0; // seperation m
const double vol_didy = 0.2295409644951028;  // km^3
const double vol_dimor = 0.001830603200702610;
const double rho_dust = 3000; // dust particle density, kg/m^3
const double Rsq_didy = 850.0/2.0 * 850.0/2.0;
const double Rsq_dimor = 150.0/2.0 * 150.0/2.0;
const double Rsq_hill = 70500.0*70500.0;  // twice Hill radius of D-D system, m

// J2
const double J2_didy = 0.0956324486828653;  // J2 of Didymos  check and adjust
const double J2_dimor = 0.113929814552540;  // J2 of Dimorphos

// SRP
const double c = 2.99792458e8;         // speed of light.
const double Fsun = 1367.0;  /* integrated stellar flux at 1 au, W/m^2 */

/* 2022-Sep-26 23:14:24.1830 UTC (moment of the impact)
 * (https://ssd.jpl.nasa.gov/horizons/app.html#/) 
 * Coordinate Center: Sun (body center) [500@10] */
const Vector3 r_DSB_t0 = {1.556582267294774E+11, 1.349129152256939E+10, -8.638156994081538E+09}; // position of Didymos System Barycenter
const Vector3 v_DSB_t0 = {-7.322785629453647E+03, 3.319798419238497E+04, 9.918308846239352E+02}; // velocity of Didymos System Barycenter
const Vector3 r_Dimor_t0 = {1.556582259038835E+11, 1.349129068894670E+10, -8.638156976265389E+09};
const Vector3 v_Dimor_t0 = {-7.322906365387563E+03, 3.319810316934613E+04, 9.918029911906725E+02};
const Vector3 r_Earth_t0 = {1.496917232477369E+11, 9.251284393768180E+09, -1.483745955286548E+06};
const Vector3 v_Earth_t0 = {-2.325353772500915E+03, 2.963131195843739E+04, -4.791516402171681E-01};

// matrix T that converts a vector from Sun body center frame to the Didymos system barycenter frame
const double T11 = -0.703595792353257;
const double T12 = -0.710438191316344;
const double T13 = 0.015183454875444;
const double T21 = 0.702824020343859;
const double T22 = -0.692584740738747;
const double T23 = 0.16237232930379;
const double T31 = -0.104839674791979;
const double T32 = 0.124915784491013;
const double T33 = 0.986612735258626;

/* define output timing */
//static const double output_days[] = {0.0, 64.44, 78.65, 83.77, 92.66, 114.75, 131.29, 153.47, 155.31, 177.46, 198.9, 230.39};
static const double output_days[] = {0.0, 0.34, 0.74, 1.14, 1.74, 2.15, 3.72, 4.72, 5.70, 11.86, 14.91};

#define NUM_OUTPUTS (sizeof(output_days) / sizeof(output_days[0]))
static const int num_outputs = NUM_OUTPUTS;
static double output_sec[NUM_OUTPUTS];
static const int max_index = num_outputs - 1;

// bodies table: Dimorphos and the Sun relative to the DSB (position, velocity, acceleration), every DT_TABLE
#define DT_TABLE 600.0
static double* table;
static double bodies_out[NUM_OUTPUTS][N_NON_DUST][7]; // bodies at the output times, DSB frame
static double m_didy, m_dimor, SRP_coe;

// a single dust particle takes steps of at most 600 s within 20 km of the DSB, growing as (d/20 km)^1.5 further out,
// and not shorter than 1e-6 s: at the sharp shadow edges IAS15 would otherwise shrink the step without end
const double cap_dt = 600.0;
const double cap_r = 20000.0;
const double min_dt = 1e-6;

// IAS15 substep spacings (integrator_ias15.c)
static const double h_ias15[8] = {0.0, 0.0562625605369221464656521910318, 0.180240691736892364987579942780,
	0.352624717113169637373907769648, 0.547153626330555383001448554766, 0.734210177215410531523210605558,
	0.885320946839095768090359771030, 0.977520613561287501891174488626};

struct dust {
	int flag;        // 1 hit Didymos, 2 hit Dimorphos
	double t_hit;
	double t_step;   // start of the current step
};

struct hit { double t; int g; };

int main(int argc, char* argv[]){
  /* Convert all output_days to seconds */
	for (int i = 0; i <= max_index; i++) {
		output_sec[i] = output_days[i] * 86400.0;
	}
	tmax = output_sec[max_index];

	/* Parse command-line arguments */
	for (int i = 1; i < argc; i++) {
		if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
			num_threads = atoi(argv[++i]);
		} else if (strcmp(argv[i], "-qpr") == 0 && i + 1 < argc) {
			Q_pr = atof(argv[++i]);
		} else if (strcmp(argv[i], "-intg") == 0 && i + 1 < argc) {
			integrator_choice = atoi(argv[++i]);
		} else if (strcmp(argv[i], "-f") == 0 && i + 1 < argc) {
			strncpy(fpath, argv[++i], sizeof(fpath));
			fpath[sizeof(fpath) - 1] = '\0';
		} else {
			fprintf(stderr, "Usage: %s -n <num_threads> -qpr <Q_pr> -intg <1|2> -f <input_file>\n", argv[0]);
			return 1;
		}
	}

	printf("Running with %d OpenMP threads\n", num_threads);
	printf("Running with Q_pr = %e\n", Q_pr);
	printf("Running with tmax = %f (automatically set from output_days)\n", tmax);
	printf("Running with dust input file = %s\n", fpath);

	/* Set the number of OpenMP threads to be the number of processors */
	//int np = omp_get_num_procs();
	omp_set_num_threads(num_threads);
	
	// Setup simulation structure
	struct reb_simulation* r = reb_simulation_create();

	// Setup constants
	if (integrator_choice == 2) {
		r->integrator = REB_INTEGRATOR_BS;
		r->ri_bs.eps_rel       = bs_eps;
		r->ri_bs.eps_abs       = bs_eps;
		printf("Using Bulirsch-Stoer integrator (eps = %e)\n", r->ri_bs.eps_rel);
	} else {
		r->integrator = REB_INTEGRATOR_IAS15;
		printf("Using IAS15 integrator\n");
	}
	r->dt                  = 1e1;    // Initial timestep, s
	r->N_active            = N_GRAVITY_SOURCES; // Didymos, Dimorphos, and the Sun generate gravity
	r->heartbeat           = heartbeat;
	r->G                   = G_const;
	
	reb_simulation_configure_box(r,sep_system*5.,1,1,1);    

	// Didymos
	double mass_didy = mass_system*vol_didy/(vol_didy+vol_dimor);
	double mass_dimor = mass_system*vol_dimor/(vol_didy+vol_dimor);
	struct reb_particle Didymos = {0};
	double r_didy_com = -vol_dimor*sep_system/(vol_didy+vol_dimor); // distance of Didymos to center of mass of the system
	double v_didy_com = sqrt(-r->G*mass_dimor/pow(sep_system,2.0)*r_didy_com);
	Didymos.m    = mass_didy;
	Didymos.r    = 850.0/2.0;
	Didymos.x    = r_didy_com;
	Didymos.y    = 0.0;
	Didymos.z    = 0.0;
	Didymos.vx   =              T11 * v_DSB_t0.x + T12 * v_DSB_t0.y + T13 * v_DSB_t0.z;
	Didymos.vy   = v_didy_com + T21 * v_DSB_t0.x + T22 * v_DSB_t0.y + T23 * v_DSB_t0.z;
	Didymos.vz   =              T31 * v_DSB_t0.x + T32 * v_DSB_t0.y + T33 * v_DSB_t0.z;
	Didymos.hash = IDX_DIDYMOS + 1;
	reb_simulation_add(r, Didymos);
    
	// Dimorphos
	struct reb_particle Dimorphos = {0};
	double r_dimor_com = vol_didy*sep_system/(vol_didy+vol_dimor);
	double v_dimor_com = -sqrt(r->G*mass_didy/pow(sep_system,2.0)*r_dimor_com);
	Dimorphos.m    = mass_dimor;
	Dimorphos.r    = 150.0/2.0;
	Dimorphos.x    = r_dimor_com;
	Dimorphos.y    = 0.0;
	Dimorphos.z    = 0.0;
	Dimorphos.vx   =               T11 * v_DSB_t0.x + T12 * v_DSB_t0.y + T13 * v_DSB_t0.z;
	Dimorphos.vy   = v_dimor_com + T21 * v_DSB_t0.x + T22 * v_DSB_t0.y + T23 * v_DSB_t0.z;
	Dimorphos.vz   =               T31 * v_DSB_t0.x + T32 * v_DSB_t0.y + T33 * v_DSB_t0.z;
	Dimorphos.hash = IDX_DIMORPHOS + 1;
	reb_simulation_add(r, Dimorphos);
	
	// Sun
	struct reb_particle star = {0};
	star.m  = mass_star;
	star.x = - T11 * r_DSB_t0.x - T12 * r_DSB_t0.y - T13 * r_DSB_t0.z;
	star.y = - T21 * r_DSB_t0.x - T22 * r_DSB_t0.y - T23 * r_DSB_t0.z;
	star.z = - T31 * r_DSB_t0.x - T32 * r_DSB_t0.y - T33 * r_DSB_t0.z;
	star.hash = IDX_SUN + 1;
	reb_simulation_add(r, star);

	// Earth (Hubble Space Telescope)
	struct reb_particle Earth = {0};
	Earth.m  = 0.;
	Earth.x = T11 * r_Earth_t0.x + T12 * r_Earth_t0.y + T13 * r_Earth_t0.z + star.x;
	Earth.y = T21 * r_Earth_t0.x + T22 * r_Earth_t0.y + T23 * r_Earth_t0.z + star.y;
	Earth.z = T31 * r_Earth_t0.x + T32 * r_Earth_t0.y + T33 * r_Earth_t0.z + star.z;
	Earth.vx = T11 * v_Earth_t0.x + T12 * v_Earth_t0.y + T13 * v_Earth_t0.z;
	Earth.vy = T21 * v_Earth_t0.x + T22 * v_Earth_t0.y + T23 * v_Earth_t0.z;
	Earth.vz = T31 * v_Earth_t0.x + T32 * v_Earth_t0.y + T33 * v_Earth_t0.z;
	Earth.hash = IDX_EARTH + 1;
	reb_simulation_add(r, Earth);
	if (r->N != N_NON_DUST) {
		reb_simulation_error(r, "Unexpected number of non-dust bodies.");
		return 1;
	}
	m_didy = Didymos.m;
	m_dimor = Dimorphos.m;
	SRP_coe = Q_pr * Fsun/c * 3.0/4.0/rho_dust;
	const double M = Didymos.m + Dimorphos.m;
	const double com[6] = {(Didymos.m * Didymos.x + Dimorphos.m * Dimorphos.x) / M, (Didymos.m * Didymos.y + Dimorphos.m * Dimorphos.y) / M,
	                       (Didymos.m * Didymos.z + Dimorphos.m * Dimorphos.z) / M, (Didymos.m * Didymos.vx + Dimorphos.m * Dimorphos.vx) / M,
	                       (Didymos.m * Didymos.vy + Dimorphos.m * Dimorphos.vy) / M, (Didymos.m * Didymos.vz + Dimorphos.m * Dimorphos.vz) / M};

	unsigned int N_scanned = 0;   // record how many particles scanned in the input particle file
	unsigned int N_didy = 0;      // record initial # of particles within radius of Didymos
	unsigned int N_dimor = 0;     // record initial # of particles within radius of Dimorphos
	unsigned int N_hill = 0;      // record initial # of particles farther than Hill radius

	// Dust particles: state in the DSB frame at t = 0
	int n = 0, n_max = 1024;
	struct reb_particle* p0 = malloc(n_max*sizeof(struct reb_particle));
	if (1){
		// open dust particles file
		FILE *dust_file = fopen(fpath, "r");
		if (dust_file == NULL) {
			fprintf(stderr, "Error: Could not open file %s\n", fpath);
			return 1;
		}

		// open a file examine the particles that are deleted
		FILE *f_dp = fopen("deleted_particles.csv", "w");
		if (f_dp == NULL) {
			reb_simulation_error(r, "Could not open file: deleted_particles.csv");
			return 1;
		}

		double disSQ_Didy, disSQ_Dimor;
		ReadParticle rp;
		char line[1024];
		while (fgets(line, sizeof(line), dust_file) != NULL) {
			const char first = line[0];
			if (first == '#' || first == '\n' || first == '\r') {
				continue;
			}
			if (sscanf(line, "%lf %lf %lf %lf %lf %lf %lf %lf %lf",
				&rp.ID, &rp.x, &rp.y, &rp.z, &rp.vx, &rp.vy, &rp.vz, &rp.radius, &rp.density) != 9) {
				continue;
			}

			N_scanned++;
			// rotate the original coordinate system around its y-axis by 180 degree
			transform(&rp);

			struct reb_particle p = {0};
			p.m = 0.0;
			p.r = rp.radius;
			p.x = rp.x + Dimorphos.x;
			p.y = rp.y + Dimorphos.y;
			p.z = rp.z + Dimorphos.z;
			p.vx = rp.vx + Dimorphos.vx;
			p.vy = rp.vy + Dimorphos.vy;
			p.vz = rp.vz + Dimorphos.vz;

			disSQ_Didy  = pow(p.x-Didymos.x,2) + pow(p.y-Didymos.y,2) + pow(p.z-Didymos.z,2);
			disSQ_Dimor = pow(p.x-Dimorphos.x,2) + pow(p.y-Dimorphos.y,2) + pow(p.z-Dimorphos.z,2);

			// skip particles that are farther than hill radius and that make up Didymos or Dimorphos
			if (disSQ_Didy < Rsq_didy){
				fprintf(f_dp, "%f,%f,%f,%d\n", rp.x, rp.y, rp.z, 1);
				N_didy++;
				continue;
			}
			if (disSQ_Dimor < Rsq_dimor){
				fprintf(f_dp, "%f,%f,%f,%d\n", rp.x, rp.y, rp.z, 2);
				N_dimor++;
				continue;
			}
			if (disSQ_Didy > Rsq_hill){
				fprintf(f_dp, "%f,%f,%f,%d\n", rp.x, rp.y, rp.z, 3);
				N_hill++;
				continue;
			}

			p.x -= com[0]; p.y -= com[1]; p.z -= com[2];
			p.vx -= com[3]; p.vy -= com[4]; p.vz -= com[5];
			p.hash = N_NON_DUST + n + 1;
			if (n == n_max) p0 = realloc(p0, (n_max *= 2)*sizeof(struct reb_particle));
			p0[n++] = p;
		}
		fclose(dust_file);
		fclose(f_dp);
	}

	fprintf(stdout, "Total # of particles scanned: %i\n", N_scanned);
	fprintf(stdout, "Total # of particles registered: %i\n", N_NON_DUST + n);
	fprintf(stdout, "# of particles within Didymos: %i\n", N_didy);
	fprintf(stdout, "# of particles within Dimorphos: %i\n", N_dimor);
	fprintf(stdout, "# of particles outside of Hill radius: %i\n", N_hill);

	system("rm -v particles.txt");
	system("rm -v collide.txt");

	omp_set_num_threads(1); // four bodies only: REBOUND's gravity loops are faster on one thread
	build_table(r);
	reb_simulation_free(r);
	omp_set_num_threads(num_threads);

	// each dust particle on its own; particle 1 carries the DSB through a step
	double* out = malloc((size_t)n*num_outputs*6*sizeof(double));
	int* n_out = malloc(n*sizeof(int));
	struct dust* d = calloc(n, sizeof(struct dust));
	const double wall0 = omp_get_wtime();
#pragma omp parallel for schedule(dynamic,1)
	for (int g=0; g<n; g++){
		struct dust x = {0};
		struct reb_simulation* s = reb_simulation_create();
		if (integrator_choice == 2) {
			s->integrator = REB_INTEGRATOR_BS;
			s->ri_bs.eps_rel = bs_eps;
			s->ri_bs.eps_abs = bs_eps;
		} else {
			s->integrator = REB_INTEGRATOR_IAS15;
			s->ri_ias15.min_dt = min_dt;
		}
		s->dt                = 1e1;
		s->G                 = G_const;
		s->gravity           = REB_GRAVITY_NONE;
		s->additional_forces = force_radiation;
		s->heartbeat         = dust_heartbeat;
		s->extras            = &x;
		reb_simulation_add(s, p0[g]);
		reb_simulation_add(s, (struct reb_particle){0});
		double* o = out + (size_t)g*num_outputs*6;
		o[0] = p0[g].x; o[1] = p0[g].y; o[2] = p0[g].z; o[3] = p0[g].vx; o[4] = p0[g].vy; o[5] = p0[g].vz;
		int k = 1;
		for (; k<num_outputs; k++){
			reb_simulation_integrate(s, output_sec[k]);
			if (x.flag) break;
			dust_to_DSB(s);
			const struct reb_particle p = s->particles[0];
			o += 6;
			o[0] = p.x; o[1] = p.y; o[2] = p.z; o[3] = p.vx; o[4] = p.vy; o[5] = p.vz;
		}
		n_out[g] = k;
		d[g] = x;
		reb_simulation_free(s);
	}
	const double wall = omp_get_wtime() - wall0;

	// particle position and velocity at the output times, DSB frame
	FILE* fp = fopen("particles.txt","wb");
	for (int i=0; i<num_outputs; i++){
		int N = N_NON_DUST;
		for (int g=0; g<n; g++) N += (n_out[g] > i);
		fwrite(&N, sizeof(int), 1, fp);
		fwrite(&output_sec[i], sizeof(double), 1, fp);
		for (int b=0; b<N_NON_DUST; b++){
			const double di = b + 1;
			fwrite(&di, sizeof(double), 1, fp);
			fwrite(bodies_out[i][b], sizeof(double), 7, fp);
		}
		for (int g=0; g<n; g++){
			if (n_out[g] <= i) continue;
			const double di = p0[g].hash;
			fwrite(&di, sizeof(double), 1, fp);
			fwrite(out + ((size_t)g*num_outputs + i)*6, sizeof(double), 6, fp);
			fwrite(&p0[g].r, sizeof(double), 1, fp);
		}
	}
	fclose(fp);

	// collided particles in the order of the collision time
	struct hit* hit = malloc(n*sizeof(struct hit));
	int n_hit = 0;
	for (int g=0; g<n; g++) if (d[g].flag) hit[n_hit++] = (struct hit){d[g].t_hit, g};
	qsort(hit, n_hit, sizeof(struct hit), by_time);
	FILE* f_c = fopen("collide.txt","wb");
	for (int k=0; k<n_hit; k++){
		const int g = hit[k].g;
		fwrite(&d[g].flag, sizeof(int), 1, f_c);
		fwrite(&p0[g].hash, sizeof(int), 1, f_c);
		fwrite(&d[g].t_hit, sizeof(double), 1, f_c);
	}
	fclose(f_c);
	printf("%d dust particles, %d collided, %.1f s\n", n, n_hit, wall);
}

void transform(ReadParticle *p) {
	// Units conversion from cgs to SI
	double new_x       = p->x / 100.0;
	double new_y       = p->y / 100.0;
	double new_z       = p->z / 100.0;
	double new_vx      = p->vx / 100.0;
	double new_vy      = p->vy / 100.0;
	double new_vz      = p->vz / 100.0;
	double new_radius  = p->radius / 100.0;
	double new_density = p->density * 1000.0;

	// Rotate frame 180 degrees around y-axis
	new_x = -new_x;
	new_z = -new_z;
	new_vx = -new_vx;
	new_vz = -new_vz;

	// Update particle's info
	p->x = new_x;
	p->y = new_y;
	p->z = new_z;
	p->vx = new_vx;
	p->vy = new_vy;
	p->vz = new_vz;
	p->radius = new_radius;
	p->density = new_density;
}

void force_radiation(struct reb_simulation* r){
	struct reb_particle* particles = r->particles;
	struct dust* d = r->extras;

	// substep time as the step start plus the substep offset; r->t itself is rounded
	double t0 = r->t, tau = 0.0;
	for (int n=0; n<8; n++){
		if (d->t_step + r->dt*h_ias15[n] == r->t){ t0 = d->t_step; tau = r->dt*h_ias15[n]; break; }
	}
	double b2[3], s[3];
	table_at(t0, tau, b2, s);
	const double q = m_dimor/m_didy;
	const double b1[3] = {-q*b2[0], -q*b2[1], -q*b2[2]};

	// the DSB accelerates with the Sun's pull on Didymos and Dimorphos
	const double e1[3] = {s[0]-b1[0], s[1]-b1[1], s[2]-b1[2]};
	const double e2[3] = {s[0]-b2[0], s[1]-b2[1], s[2]-b2[2]};
	const double r1 = sqrt(e1[0]*e1[0] + e1[1]*e1[1] + e1[2]*e1[2]);
	const double r2 = sqrt(e2[0]*e2[0] + e2[1]*e2[1] + e2[2]*e2[2]);
	const double f1 = r->G*mass_star/(r1*r1*r1), f2 = r->G*mass_star/(r2*r2*r2);
	const double m_bin = m_didy + m_dimor;
	particles[1].ax = (m_didy*f1*e1[0] + m_dimor*f2*e2[0])/m_bin;
	particles[1].ay = (m_didy*f1*e1[1] + m_dimor*f2*e2[1])/m_bin;
	particles[1].az = (m_didy*f1*e1[2] + m_dimor*f2*e2[2])/m_bin;

	// Sun-Didymos and Sun-Dimorphos vectors
	const double prx_didy_star = -e1[0]/r1, pry_didy_star = -e1[1]/r1, prz_didy_star = -e1[2]/r1;
	const double prx_dimor_star = -e2[0]/r2, pry_dimor_star = -e2[1]/r2, prz_dimor_star = -e2[2]/r2;

	// set up vector
	const struct reb_particle p = particles[0];
	const double Dx = particles[1].x, Dy = particles[1].y, Dz = particles[1].z;
	const double prx_star  = p.x - (s[0] + Dx);
	const double pry_star  = p.y - (s[1] + Dy);
	const double prz_star  = p.z - (s[2] + Dz);
	const double prx_didy  = p.x - (b1[0] + Dx);
	const double pry_didy  = p.y - (b1[1] + Dy);
	const double prz_didy  = p.z - (b1[2] + Dz);
	const double prx_dimor = p.x - (b2[0] + Dx);
	const double pry_dimor = p.y - (b2[1] + Dy);
	const double prz_dimor = p.z - (b2[2] + Dz);

	// gravity of the Sun, Didymos and Dimorphos
	const double rs2 = prx_star*prx_star + pry_star*pry_star + prz_star*prz_star, rs = sqrt(rs2);
	const double rd2 = prx_didy*prx_didy + pry_didy*pry_didy + prz_didy*prz_didy, rd = sqrt(rd2);
	const double rm2 = prx_dimor*prx_dimor + pry_dimor*pry_dimor + prz_dimor*prz_dimor, rm = sqrt(rm2);
	const double gs = -r->G*mass_star/(rs2*rs), gd = -r->G*m_didy/(rd2*rd), gm = -r->G*m_dimor/(rm2*rm);
	double ax = gs*prx_star + gd*prx_didy + gm*prx_dimor;
	double ay = gs*pry_star + gd*pry_didy + gm*pry_dimor;
	double az = gs*prz_star + gd*prz_didy + gm*prz_dimor;

	double pr_particle;
	double dfactor;
	unsigned int flag_noshadow = 1;

	/* radiation force */
	// check if is in the shadow of Didymos
	pr_particle = prx_didy*prx_didy_star + pry_didy*pry_didy_star + prz_didy*prz_didy_star;
	if ( pr_particle > 0.0 ) {
		double prx_body_rad = prx_didy - pr_particle*prx_didy_star;  // radial vector of dust relative to the Sun-Didymos direction
		double pry_body_rad = pry_didy - pr_particle*pry_didy_star;  // radial vector of dust relative to the Sun-Didymos direction
		double prz_body_rad = prz_didy - pr_particle*prz_didy_star;  // radial vector of dust relative to the Sun-Didymos direction
		if ( prx_body_rad*prx_body_rad + pry_body_rad*pry_body_rad + prz_body_rad*prz_body_rad < Rsq_didy )
			flag_noshadow = 0;
	}

	// check if is in the shadow of Dimorphos
	pr_particle = prx_dimor*prx_dimor_star + pry_dimor*pry_dimor_star + prz_dimor*prz_dimor_star;
	if ( pr_particle > 0.0 ) {
		double prx_body_rad = prx_dimor - pr_particle*prx_dimor_star;  // radial vector of dust relative to the Sun-Dimorphos direction
		double pry_body_rad = pry_dimor - pr_particle*pry_dimor_star;  // radial vector of dust relative to the Sun-Dimorphos direction
		double prz_body_rad = prz_dimor - pr_particle*prz_dimor_star;  // radial vector of dust relative to the Sun-Dimorphos direction
		if ( prx_body_rad*prx_body_rad + pry_body_rad*pry_body_rad + prz_body_rad*prz_body_rad < Rsq_dimor )
			flag_noshadow = 0;
	}

	// add radiation pressure if not in shadow
	if ( flag_noshadow ) {
		pr_particle = rs;     // distance relative to star
		const double u = AU/pr_particle;
		dfactor = SRP_coe/p.r * (u*u);
		ax += dfactor*prx_star/pr_particle;
		ay += dfactor*pry_star/pr_particle;
		az += dfactor*prz_star/pr_particle;
	}

	// J2 of Didymos
	dfactor  = 3.0*r->G*J2_didy*m_didy*(850.0/2.0)*(850.0/2.0)/2./(rd2*rd2*rd2*rd);
	ax += dfactor*prx_didy*(prx_didy*prx_didy + pry_didy*pry_didy - 4.*prz_didy*prz_didy);
	ay += dfactor*pry_didy*(prx_didy*prx_didy + pry_didy*pry_didy - 4.*prz_didy*prz_didy);
	az += dfactor*prz_didy*(3.*(prx_didy*prx_didy + pry_didy*pry_didy) - 2.*prz_didy*prz_didy);

	// J2 of Dimorphos
	dfactor  = 3.0*r->G*J2_dimor*m_dimor*(150.0/2.0)*(150.0/2.0)/2./(rm2*rm2*rm2*rm);
	ax += dfactor*prx_dimor*(prx_dimor*prx_dimor + pry_dimor*pry_dimor - 4.*prz_dimor*prz_dimor);
	ay += dfactor*pry_dimor*(prx_dimor*prx_dimor + pry_dimor*pry_dimor - 4.*prz_dimor*prz_dimor);
	az += dfactor*prz_dimor*(3.*(prx_dimor*prx_dimor + pry_dimor*pry_dimor) - 2.*prz_dimor*prz_dimor);

	particles[0].ax = ax;
	particles[0].ay = ay;
	particles[0].az = az;
}

void dust_heartbeat(struct reb_simulation* r){
	struct dust* d = r->extras;
	struct reb_particle* particles = r->particles;

//----------------remove collided particles-----------------
	if(reb_simulation_output_check(r, 60.0)){
		double b2[3], s[3];
		table_at(r->t, 0.0, b2, s);
		const double q = m_dimor/m_didy;
		const struct reb_particle p = particles[0];
		const struct reb_particle D = particles[1];
		const double x1 = p.x - (-q*b2[0] + D.x), y1 = p.y - (-q*b2[1] + D.y), z1 = p.z - (-q*b2[2] + D.z);
		const double x2 = p.x - (b2[0] + D.x), y2 = p.y - (b2[1] + D.y), z2 = p.z - (b2[2] + D.z);
		if (x1*x1 + y1*y1 + z1*z1 < Rsq_didy)
			d->flag = 1; // collide with Didymos
		else if (x2*x2 + y2*y2 + z2*z2 < Rsq_dimor)
			d->flag = 2; // collide with Dimorphos
		if (d->flag){
			d->t_hit = r->t;
			r->status = REB_STATUS_USER;
			return;
		}
		dust_to_DSB(r);
	}

	// step cap
	const double dx = particles[0].x - particles[1].x, dy = particles[0].y - particles[1].y, dz = particles[0].z - particles[1].z;
	const double d2 = dx*dx + dy*dy + dz*dz;
	const double cap = d2 > cap_r*cap_r ? cap_dt*pow(d2/(cap_r*cap_r), 0.75) : cap_dt;
	if (r->dt > cap) r->dt = cap;
	d->t_step = r->t;
}

// move_to_DSB for one dust particle: particle 1 is the DSB
void dust_to_DSB(struct reb_simulation* r){
	struct reb_particle* particles = r->particles;
	particles[0].x -= particles[1].x; particles[0].y -= particles[1].y; particles[0].z -= particles[1].z;
	particles[0].vx -= particles[1].vx; particles[0].vy -= particles[1].vy; particles[0].vz -= particles[1].vz;
	particles[1].x = particles[1].y = particles[1].z = 0.0;
	particles[1].vx = particles[1].vy = particles[1].vz = 0.0;
}

void reb_move_to_Didymos(struct reb_simulation* const r){
	const int N_real = r->N - r->N_var;
	if (N_real>0){
		struct reb_particle* restrict const particles = r->particles;
		struct reb_particle hel = r->particles[IDX_DIDYMOS];
		// Note: Variational particles will not be affected.
		for (int i=1;i<N_real;i++){
			particles[i].x  -= hel.x;
			particles[i].y  -= hel.y;
			particles[i].z  -= hel.z;
		}
		r->particles[IDX_DIDYMOS].x = 0.;
		r->particles[IDX_DIDYMOS].y = 0.;
		r->particles[IDX_DIDYMOS].z = 0.;
	}
}

void reb_simulation_move_to_DSB(struct reb_simulation* const r){
	const int N_real = r->N - r->N_var;
	if (N_real>0){
		struct reb_particle* restrict const particles = r->particles;
		struct reb_particle Didy = r->particles[IDX_DIDYMOS];
		struct reb_particle Dimor = r->particles[IDX_DIMORPHOS];
		// position and velocity of the center of mass of Didymos and Dimorphos
		double com_x = (Didy.m * Didy.x + Dimor.m * Dimor.x) / (Didy.m + Dimor.m);
		double com_y = (Didy.m * Didy.y + Dimor.m * Dimor.y) / (Didy.m + Dimor.m);
		double com_z = (Didy.m * Didy.z + Dimor.m * Dimor.z) / (Didy.m + Dimor.m);
		double com_vx = (Didy.m * Didy.vx + Dimor.m * Dimor.vx) / (Didy.m + Dimor.m);
		double com_vy = (Didy.m * Didy.vy + Dimor.m * Dimor.vy) / (Didy.m + Dimor.m);
		double com_vz = (Didy.m * Didy.vz + Dimor.m * Dimor.vz) / (Didy.m + Dimor.m);
		// Note: Variational particles will not be affected.
		for (int i=0;i<N_real;i++){
			particles[i].x  -= com_x;
			particles[i].y  -= com_y;
			particles[i].z  -= com_z;
			particles[i].vx  -= com_vx;
			particles[i].vy  -= com_vy;
			particles[i].vz  -= com_vz;
		}
	}
}


void heartbeat(struct reb_simulation* r){
	if (reb_simulation_output_check(r, 60.0)) reb_simulation_move_to_DSB(r);
}

// one table row: Dimorphos and the Sun relative to the DSB
void table_row(struct reb_simulation* r, double* row){
	const struct reb_particle* p = r->particles;
	const double M = p[0].m + p[1].m;
	const double C[3] = {(p[0].m*p[0].x + p[1].m*p[1].x)/M, (p[0].m*p[0].y + p[1].m*p[1].y)/M, (p[0].m*p[0].z + p[1].m*p[1].z)/M};
	const double CV[3] = {(p[0].m*p[0].vx + p[1].m*p[1].vx)/M, (p[0].m*p[0].vy + p[1].m*p[1].vy)/M, (p[0].m*p[0].vz + p[1].m*p[1].vz)/M};
	double X[3][3], A[3][3];
	for (int i=0;i<3;i++){ X[i][0] = p[i].x; X[i][1] = p[i].y; X[i][2] = p[i].z; A[i][0] = A[i][1] = A[i][2] = 0.0; }
	for (int i=0;i<3;i++) for (int j=0;j<3;j++){
		if (i==j) continue;
		const double d[3] = {X[j][0]-X[i][0], X[j][1]-X[i][1], X[j][2]-X[i][2]};
		const double rr = sqrt(d[0]*d[0] + d[1]*d[1] + d[2]*d[2]);
		const double f = r->G*p[j].m/(rr*rr*rr);
		for (int k=0;k<3;k++) A[i][k] += f*d[k];
	}
	for (int k=0;k<3;k++){
		const double AD = (p[0].m*A[0][k] + p[1].m*A[1][k])/M;
		row[k]    = X[1][k] - C[k];
		row[6+k]  = A[1][k] - AD;
		row[9+k]  = X[2][k] - C[k];
		row[15+k] = A[2][k] - AD;
	}
	row[3] = p[1].vx - CV[0]; row[4] = p[1].vy - CV[1]; row[5] = p[1].vz - CV[2];
	row[12] = p[2].vx - CV[0]; row[13] = p[2].vy - CV[1]; row[14] = p[2].vz - CV[2];
}

void store_bodies(struct reb_simulation* r, int io){
	const struct reb_particle* p = r->particles;
	const double M = p[0].m + p[1].m;
	const double C[6] = {(p[0].m*p[0].x + p[1].m*p[1].x)/M, (p[0].m*p[0].y + p[1].m*p[1].y)/M, (p[0].m*p[0].z + p[1].m*p[1].z)/M,
	                     (p[0].m*p[0].vx + p[1].m*p[1].vx)/M, (p[0].m*p[0].vy + p[1].m*p[1].vy)/M, (p[0].m*p[0].vz + p[1].m*p[1].vz)/M};
	for (int b=0;b<N_NON_DUST;b++){
		bodies_out[io][b][0] = p[b].x - C[0]; bodies_out[io][b][1] = p[b].y - C[1]; bodies_out[io][b][2] = p[b].z - C[2];
		bodies_out[io][b][3] = p[b].vx - C[3]; bodies_out[io][b][4] = p[b].vy - C[4]; bodies_out[io][b][5] = p[b].vz - C[5];
		bodies_out[io][b][6] = p[b].r;
	}
}

void build_table(struct reb_simulation* r){
	const long n = (long)(tmax/DT_TABLE) + 1;
	table = malloc((n+1)*18*sizeof(double));
	int io = 0;
	for (long k=0;k<=n;k++){
		const double tk = k*DT_TABLE;
		while (io < num_outputs && output_sec[io] < tk - 1e-9){
			reb_simulation_integrate(r, output_sec[io]);
			store_bodies(r, io++);
		}
		reb_simulation_integrate(r, tk);
		table_row(r, table + 18*k);
		if (io < num_outputs && fabs(output_sec[io] - tk) < 1e-9) store_bodies(r, io++);
	}
}

// Dimorphos (b2) and the Sun (s) relative to the DSB at t0 + tau
void table_at(const double t0, const double tau, double* b2, double* s){
	const long k = (long)floor((t0 + tau)/DT_TABLE);
	const double u = ((t0 - k*DT_TABLE) + tau)/DT_TABLE;
	const double* A = table + 18*k;
	const double* B = A + 18;
	const double u2 = u*u, u3 = u2*u, u4 = u3*u, u5 = u4*u;
	const double h0 = 1.0 - 10.0*u3 + 15.0*u4 - 6.0*u5;
	const double h1 = (u - 6.0*u3 + 8.0*u4 - 3.0*u5)*DT_TABLE;
	const double h2 = (0.5*u2 - 1.5*u3 + 1.5*u4 - 0.5*u5)*DT_TABLE*DT_TABLE;
	const double h3 = 10.0*u3 - 15.0*u4 + 6.0*u5;
	const double h4 = (-4.0*u3 + 7.0*u4 - 3.0*u5)*DT_TABLE;
	const double h5 = (0.5*u3 - u4 + 0.5*u5)*DT_TABLE*DT_TABLE;
	for (int j=0;j<3;j++){
		b2[j] = h0*A[j] + h1*A[3+j] + h2*A[6+j] + h3*B[j] + h4*B[3+j] + h5*B[6+j];
		s[j] = A[9+j] + (h1*A[12+j] + h2*A[15+j] + h3*(B[9+j] - A[9+j]) + h4*B[12+j] + h5*B[15+j]);
	}
}

int by_time(const void* a, const void* b){
	const struct hit* x = a;
	const struct hit* y = b;
	if (x->t != y->t) return x->t < y->t ? -1 : 1;
	return x->g - y->g;
}
