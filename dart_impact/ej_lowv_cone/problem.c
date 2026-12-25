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
 * The dust is massless: the bodies are integrated first and tabulated,
 * then each dust particle is integrated separately.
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
void force_J2(struct reb_simulation* r);
void heartbeat(struct reb_simulation* r);
void reb_simulation_move_to_DSB(struct reb_simulation* const r);
void build_table(struct reb_simulation* r);
void table_at(const double t, struct reb_particle* body);
int compare_t_hit(const void* a, const void* b);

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
const double mass_system = 5.2265e11; // kg
const double mass_dimor = 4.4656e9;
const double sep_system = 1183.50; // seperation at the impact, m
const double vt_system = 0.170618; // transverse relative speed after the impact, m/s
const double vr_system = 3.501e-4; // radial relative speed after the impact, m/s
const double rho_dust = 3000; // dust particle density, kg/m^3
const double Rsq_didy = 850.0/2.0 * 850.0/2.0;
const double Rsq_dimor = 150.0/2.0 * 150.0/2.0;
const double Rsq_hill = 70500.0*70500.0;  // twice Hill radius of D-D system, m

// J2
const double J2_didy = 0.0956324486828653;  // J2 of Didymos  check and adjust
const double J2_dimor = 0.113929814552540 * (175.0/150.0)*(175.0/150.0);  // J2 of Dimorphos; 0.1139 is for a radius of 175/2 m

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

// position, velocity and acceleration of Didymos, Dimorphos and the Sun relative to the DSB, every DT_TABLE seconds
#define DT_TABLE 600.0
static double* table;
static struct reb_particle bodies_out[NUM_OUTPUTS][N_NON_DUST];  // bodies at the output times

const double eta = 0.05;  // dust timestep <= eta*sqrt(d^3/(G m)) at distance d from a body of mass m

struct dust {
	unsigned int hash;
	int flag;       // 1: Didymos, 2: Dimorphos
	double t_hit;
	int n_out;      // number of outputs written
};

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
	r->G                   = G_const;
	r->additional_forces   = force_J2;
	
	reb_simulation_configure_box(r,sep_system*5.,1,1,1);    

	// Didymos
	double mass_didy = mass_system - mass_dimor;
	struct reb_particle Didymos = {0};
	double r_didy_com = -mass_dimor*sep_system/mass_system; // distance of Didymos to center of mass of the system
	double v_didy_com = -vt_system*r_didy_com/sep_system;
	Didymos.m    = mass_didy;
	Didymos.r    = 850.0/2.0;
	Didymos.x    = r_didy_com;
	Didymos.y    = 0.0;
	Didymos.z    = 0.0;
	Didymos.vx   = vr_system*r_didy_com/sep_system + T11 * v_DSB_t0.x + T12 * v_DSB_t0.y + T13 * v_DSB_t0.z;
	Didymos.vy   = v_didy_com + T21 * v_DSB_t0.x + T22 * v_DSB_t0.y + T23 * v_DSB_t0.z;
	Didymos.vz   =              T31 * v_DSB_t0.x + T32 * v_DSB_t0.y + T33 * v_DSB_t0.z;
	Didymos.hash = IDX_DIDYMOS + 1;
	reb_simulation_add(r, Didymos);
    
	// Dimorphos
	struct reb_particle Dimorphos = {0};
	double r_dimor_com = mass_didy*sep_system/mass_system;
	double v_dimor_com = -vt_system*r_dimor_com/sep_system;
	Dimorphos.m    = mass_dimor;
	Dimorphos.r    = 150.0/2.0;
	Dimorphos.x    = r_dimor_com;
	Dimorphos.y    = 0.0;
	Dimorphos.z    = 0.0;
	Dimorphos.vx   = vr_system*r_dimor_com/sep_system + T11 * v_DSB_t0.x + T12 * v_DSB_t0.y + T13 * v_DSB_t0.z;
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
	reb_simulation_move_to_DSB(r);
	Didymos = r->particles[IDX_DIDYMOS];
	Dimorphos = r->particles[IDX_DIMORPHOS];
	omp_set_num_threads(1);  // REBOUND's parallel loops are far slower than serial for four bodies
	build_table(r);
	omp_set_num_threads(num_threads);

	unsigned int N_scanned = 0;   // record how many particles scanned in the input particle file
	unsigned int N_didy = 0;      // record initial # of particles within radius of Didymos
	unsigned int N_dimor = 0;     // record initial # of particles within radius of Dimorphos
	unsigned int N_hill = 0;      // record initial # of particles farther than Hill radius

	// Dust particles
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

			p.hash = (unsigned int)r->N + 1;
			reb_simulation_add(r, p);
		}
		fclose(dust_file);
		fclose(f_dp);
	}

	fprintf(stdout, "Total # of particles scanned: %i\n", N_scanned);
	fprintf(stdout, "Total # of particles registered: %i\n", r->N);
	fprintf(stdout, "# of particles within Didymos: %i\n", N_didy);
	fprintf(stdout, "# of particles within Dimorphos: %i\n", N_dimor);
	fprintf(stdout, "# of particles outside of Hill radius: %i\n", N_hill);

	system("rm -v particles.txt");
	system("rm -v collide.txt");

	// integrate the dust particles one by one
	const int n = r->N - N_NON_DUST;
	const struct reb_particle* dust0 = r->particles + N_NON_DUST;
	double* out = malloc((size_t)n*num_outputs*6*sizeof(double));
	struct dust* d = calloc(n, sizeof(struct dust));
#pragma omp parallel
	{
		struct reb_simulation* s = reb_simulation_create();
		s->G                 = G_const;
		s->gravity           = REB_GRAVITY_NONE;
		s->additional_forces = force_radiation;
		s->heartbeat         = heartbeat;
		s->ri_ias15.min_dt   = 1e-6;  // s; at the shadow edges IAS15 would otherwise shrink dt without end
#pragma omp for schedule(dynamic)
		for (int g=0; g<n; g++){
			reb_simulation_remove_all_particles(s);
			reb_integrator_ias15_reset(s);
			reb_simulation_add(s, dust0[g]);
			s->t      = 0.0;
			s->dt     = 1e1;
			s->extras = &d[g];
			d[g].hash = dust0[g].hash;
			for (int i=0; i<num_outputs; i++){
				reb_simulation_integrate(s, output_sec[i]);
				if (d[g].flag) break;
				const struct reb_particle p = s->particles[0];
				double* o = out + ((size_t)g*num_outputs + i)*6;
				o[0] = p.x;
				o[1] = p.y;
				o[2] = p.z;
				o[3] = p.vx;
				o[4] = p.vy;
				o[5] = p.vz;
				d[g].n_out++;
			}
		}
		reb_simulation_free(s);
	}

	// output particle position and velocity
	FILE* fp = fopen("particles.txt","wb");
	for (int i=0; i<num_outputs; i++){
		int N = N_NON_DUST;
		for (int g=0; g<n; g++) N += d[g].n_out > i;
		fwrite( &(N), sizeof(int), 1, fp);
		fwrite( &(output_sec[i]), sizeof(double), 1, fp);
		for (int b=0; b<N_NON_DUST; b++){
			const struct reb_particle p = bodies_out[i][b];
			const double x[8] = {p.hash, p.x, p.y, p.z, p.vx, p.vy, p.vz, p.r};
			fwrite(x, sizeof(double), 8, fp);
		}
		for (int g=0; g<n; g++){
			if (d[g].n_out <= i) continue;
			const double* o = out + ((size_t)g*num_outputs + i)*6;
			const double x[8] = {dust0[g].hash, o[0], o[1], o[2], o[3], o[4], o[5], dust0[g].r};
			fwrite(x, sizeof(double), 8, fp);
		}
	}
	fclose(fp);

	// record collided particles, sorted by time
	int n_hit = 0;
	for (int g=0; g<n; g++) if (d[g].flag) d[n_hit++] = d[g];
	qsort(d, n_hit, sizeof(struct dust), compare_t_hit);
	FILE* f_c = fopen("collide.txt","wb");
	for (int k=0; k<n_hit; k++){
		fwrite( &(d[k].flag), sizeof(int), 1, f_c );
		fwrite( &(d[k].hash), sizeof(int), 1, f_c );
		fwrite( &(d[k].t_hit), sizeof(double), 1, f_c );
	}
	fclose(f_c);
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
	double SRP_coe = Q_pr * Fsun/c * 3.0/4.0/rho_dust;

	struct reb_particle* particles = r->particles;
	struct reb_particle body[N_GRAVITY_SOURCES];
	table_at(r->t, body);
	const struct reb_particle Didymos = body[IDX_DIDYMOS];
	const struct reb_particle Dimorphos = body[IDX_DIMORPHOS];
	const struct reb_particle star = body[IDX_SUN];            // cache
	const int N = r->N;
	
	double pr;
	// Sun-Didymos vector
	double prx_didy_star = Didymos.x-star.x;
	double pry_didy_star = Didymos.y-star.y;
	double prz_didy_star = Didymos.z-star.z;
	pr = 1.0/sqrt(prx_didy_star*prx_didy_star + pry_didy_star*pry_didy_star + prz_didy_star*prz_didy_star);
	prx_didy_star *= pr;
	pry_didy_star *= pr;
	prz_didy_star *= pr;
	const double a_didy_star = r->G*star.m*pr*pr;
	
	// Sun-Dimorphos vector
	double prx_dimor_star = Dimorphos.x-star.x;
	double pry_dimor_star = Dimorphos.y-star.y;
	double prz_dimor_star = Dimorphos.z-star.z;
	pr = 1.0/sqrt(prx_dimor_star*prx_dimor_star + pry_dimor_star*pry_dimor_star + prz_dimor_star*prz_dimor_star);
	prx_dimor_star *= pr;
	pry_dimor_star *= pr;
	prz_dimor_star *= pr;
	const double a_dimor_star = r->G*star.m*pr*pr;

	// acceleration of the DSB by the Sun
	const double w = Didymos.m/(Didymos.m+Dimorphos.m);
	const double ax_DSB = -w*a_didy_star*prx_didy_star - (1.-w)*a_dimor_star*prx_dimor_star;
	const double ay_DSB = -w*a_didy_star*pry_didy_star - (1.-w)*a_dimor_star*pry_dimor_star;
	const double az_DSB = -w*a_didy_star*prz_didy_star - (1.-w)*a_dimor_star*prz_dimor_star;
	
	
	for (int i=0;i<N;i++){

		const struct reb_particle p = particles[i]; // cache
		
		// set up vector
		const double prx_star  = p.x-star.x;
		const double pry_star  = p.y-star.y;
		const double prz_star  = p.z-star.z;
		const double prx_didy = p.x-Didymos.x;
		const double pry_didy = p.y-Didymos.y;
		const double prz_didy = p.z-Didymos.z;
		const double prx_dimor = p.x-Dimorphos.x;
		const double pry_dimor = p.y-Dimorphos.y;
		const double prz_dimor = p.z-Dimorphos.z;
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
			pr_particle = sqrt(prx_star*prx_star + pry_star*pry_star + prz_star*prz_star);     // distance relative to star
			//const double prvx = p.vx-star.vx;
			//const double prvy = p.vy-star.vy;
			//const double prvz = p.vz-star.vz;
			//const double rdot = (prvx*prx_star + prvy*pry_star + prvz*prz_star)/pr;     // radial velocity relative to star
			dfactor = SRP_coe/p.r * (AU/pr_particle)*(AU/pr_particle);

			// Equation (5) of Burns, Lamy, Soter (1979)
			//particles[i].ax += dfactor*((1.-rdot/c)*prx_star/pr - prvx/c);
			//particles[i].ay += dfactor*((1.-rdot/c)*pry_star/pr - prvy/c);
			//particles[i].az += dfactor*((1.-rdot/c)*prz_star/pr - prvz/c);
			particles[i].ax += dfactor*prx_star/pr_particle;
			particles[i].ay += dfactor*pry_star/pr_particle;
			particles[i].az += dfactor*prz_star/pr_particle;
		}
		
		// J2 of Didymos
		pr_particle = prx_didy*prx_didy + pry_didy*pry_didy + prz_didy*prz_didy;
		dfactor  = -3.0*r->G*J2_didy*Didymos.m*Didymos.r*Didymos.r/2./(pr_particle*pr_particle*pr_particle*sqrt(pr_particle));
		particles[i].ax += dfactor*prx_didy*(prx_didy*prx_didy + pry_didy*pry_didy - 4.*prz_didy*prz_didy);
		particles[i].ay += dfactor*pry_didy*(prx_didy*prx_didy + pry_didy*pry_didy - 4.*prz_didy*prz_didy);
		particles[i].az += dfactor*prz_didy*(3.*(prx_didy*prx_didy + pry_didy*pry_didy) - 2.*prz_didy*prz_didy);
		
		// J2 of Dimorphos
		pr_particle = prx_dimor*prx_dimor + pry_dimor*pry_dimor + prz_dimor*prz_dimor;
		dfactor  = -3.0*r->G*J2_dimor*Dimorphos.m*Dimorphos.r*Dimorphos.r/2./(pr_particle*pr_particle*pr_particle*sqrt(pr_particle));
		particles[i].ax += dfactor*prx_dimor*(prx_dimor*prx_dimor + pry_dimor*pry_dimor - 4.*prz_dimor*prz_dimor);
		particles[i].ay += dfactor*pry_dimor*(prx_dimor*prx_dimor + pry_dimor*pry_dimor - 4.*prz_dimor*prz_dimor);
		particles[i].az += dfactor*prz_dimor*(3.*(prx_dimor*prx_dimor + pry_dimor*pry_dimor) - 2.*prz_dimor*prz_dimor);

		// gravity of the Sun, Didymos and Dimorphos, in the frame of the DSB
		pr_particle = prx_star*prx_star + pry_star*pry_star + prz_star*prz_star;
		dfactor  = -r->G*star.m/(pr_particle*sqrt(pr_particle));
		particles[i].ax += dfactor*prx_star - ax_DSB;
		particles[i].ay += dfactor*pry_star - ay_DSB;
		particles[i].az += dfactor*prz_star - az_DSB;
		pr_particle = prx_didy*prx_didy + pry_didy*pry_didy + prz_didy*prz_didy;
		dfactor  = -r->G*Didymos.m/(pr_particle*sqrt(pr_particle));
		particles[i].ax += dfactor*prx_didy;
		particles[i].ay += dfactor*pry_didy;
		particles[i].az += dfactor*prz_didy;
		pr_particle = prx_dimor*prx_dimor + pry_dimor*pry_dimor + prz_dimor*prz_dimor;
		dfactor  = -r->G*Dimorphos.m/(pr_particle*sqrt(pr_particle));
		particles[i].ax += dfactor*prx_dimor;
		particles[i].ay += dfactor*pry_dimor;
		particles[i].az += dfactor*prz_dimor;
	}
}

// J2 of Didymos on the mutual orbit
void force_J2(struct reb_simulation* r){
	struct reb_particle* particles = r->particles;
	const struct reb_particle Didymos = particles[IDX_DIDYMOS];
	const struct reb_particle Dimorphos = particles[IDX_DIMORPHOS];
	const double prx = Dimorphos.x-Didymos.x;
	const double pry = Dimorphos.y-Didymos.y;
	const double prz = Dimorphos.z-Didymos.z;
	const double pr = prx*prx + pry*pry + prz*prz;
	const double dfactor = -3.0*r->G*J2_didy*Didymos.r*Didymos.r/2./(pr*pr*pr*sqrt(pr));
	const double ax = dfactor*prx*(prx*prx + pry*pry - 4.*prz*prz);
	const double ay = dfactor*pry*(prx*prx + pry*pry - 4.*prz*prz);
	const double az = dfactor*prz*(3.*(prx*prx + pry*pry) - 2.*prz*prz);
	particles[IDX_DIMORPHOS].ax += Didymos.m*ax;
	particles[IDX_DIMORPHOS].ay += Didymos.m*ay;
	particles[IDX_DIMORPHOS].az += Didymos.m*az;
	particles[IDX_DIDYMOS].ax -= Dimorphos.m*ax;
	particles[IDX_DIDYMOS].ay -= Dimorphos.m*ay;
	particles[IDX_DIDYMOS].az -= Dimorphos.m*az;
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
	struct dust* d = r->extras;
	struct reb_particle body[N_GRAVITY_SOURCES];
	table_at(r->t, body);
	const struct reb_particle Didymos = body[IDX_DIDYMOS];
	const struct reb_particle Dimorphos = body[IDX_DIMORPHOS];
	const struct reb_particle p = r->particles[0];

	const double dDisSQ_Didy  = pow(p.x-Didymos.x,2) + pow(p.y-Didymos.y,2) + pow(p.z-Didymos.z,2);
	const double dDisSQ_Dimor = pow(p.x-Dimorphos.x,2) + pow(p.y-Dimorphos.y,2) + pow(p.z-Dimorphos.z,2);

//----------------stop collided particles-----------------
	if (dDisSQ_Didy < Rsq_didy)
		d->flag = 1; // collide with Didymos
	else if (dDisSQ_Dimor < Rsq_dimor)
		d->flag = 2; // collide with Dimorphos
	if (d->flag) {
		d->t_hit = r->t;
		r->status = REB_STATUS_USER;
		return;
	}

//----------------limit the timestep near the bodies------
	const double dt_didy  = eta*sqrt(dDisSQ_Didy*sqrt(dDisSQ_Didy)/(r->G*Didymos.m));
	const double dt_dimor = eta*sqrt(dDisSQ_Dimor*sqrt(dDisSQ_Dimor)/(r->G*Dimorphos.m));
	if (r->dt > dt_didy) r->dt = dt_didy;
	if (r->dt > dt_dimor) r->dt = dt_dimor;
}

// integrate the bodies and fill the table
void build_table(struct reb_simulation* r){
	const long n_rows = (long)(tmax/DT_TABLE) + 2;
	table = malloc(n_rows*N_GRAVITY_SOURCES*9*sizeof(double));
	int i = 0;
	for (long k=0; k<n_rows; k++){
		for (; i<num_outputs && output_sec[i]<=k*DT_TABLE; i++){
			reb_simulation_integrate(r, output_sec[i]);
			reb_simulation_move_to_DSB(r);
			memcpy(bodies_out[i], r->particles, sizeof(bodies_out[i]));
		}
		reb_simulation_integrate(r, k*DT_TABLE);
		reb_simulation_move_to_DSB(r);
		reb_simulation_update_acceleration(r);
		const struct reb_particle* p = r->particles;
		const double w = p[IDX_DIDYMOS].m/(p[IDX_DIDYMOS].m+p[IDX_DIMORPHOS].m);
		const double ax_DSB = w*p[IDX_DIDYMOS].ax + (1.-w)*p[IDX_DIMORPHOS].ax;
		const double ay_DSB = w*p[IDX_DIDYMOS].ay + (1.-w)*p[IDX_DIMORPHOS].ay;
		const double az_DSB = w*p[IDX_DIDYMOS].az + (1.-w)*p[IDX_DIMORPHOS].az;
		for (int b=0; b<N_GRAVITY_SOURCES; b++){
			const double row[9] = {p[b].x, p[b].y, p[b].z, p[b].vx, p[b].vy, p[b].vz, p[b].ax-ax_DSB, p[b].ay-ay_DSB, p[b].az-az_DSB};
			memcpy(table + (k*N_GRAVITY_SOURCES + b)*9, row, sizeof(row));
		}
	}
}

// Didymos, Dimorphos and the Sun at time t, by quintic Hermite interpolation of the table
void table_at(const double t, struct reb_particle* body){
	const long k = (long)(t/DT_TABLE);
	const double u = t/DT_TABLE - k;
	const double u3 = u*u*u;
	const double u4 = u3*u;
	const double u5 = u4*u;
	const double h0 = 1. - 10.*u3 + 15.*u4 - 6.*u5;
	const double h1 = (u - 6.*u3 + 8.*u4 - 3.*u5)*DT_TABLE;
	const double h2 = (0.5*u*u - 1.5*u3 + 1.5*u4 - 0.5*u5)*DT_TABLE*DT_TABLE;
	const double h3 = 10.*u3 - 15.*u4 + 6.*u5;
	const double h4 = (-4.*u3 + 7.*u4 - 3.*u5)*DT_TABLE;
	const double h5 = (0.5*u3 - u4 + 0.5*u5)*DT_TABLE*DT_TABLE;
	for (int b=0; b<N_GRAVITY_SOURCES; b++){
		const double* A = table + (k*N_GRAVITY_SOURCES + b)*9;
		const double* B = A + N_GRAVITY_SOURCES*9;
		body[b] = bodies_out[0][b];
		body[b].x = h0*A[0] + h1*A[3] + h2*A[6] + h3*B[0] + h4*B[3] + h5*B[6];
		body[b].y = h0*A[1] + h1*A[4] + h2*A[7] + h3*B[1] + h4*B[4] + h5*B[7];
		body[b].z = h0*A[2] + h1*A[5] + h2*A[8] + h3*B[2] + h4*B[5] + h5*B[8];
	}
}

int compare_t_hit(const void* a, const void* b){
	const double ta = ((const struct dust*)a)->t_hit;
	const double tb = ((const struct dust*)b)->t_hit;
	return (ta > tb) - (ta < tb);
}
