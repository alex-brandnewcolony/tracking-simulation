// includes, system
#include "importData.cpp"
#include <iostream>
#include <iomanip>
#include <string>
#include <fstream>
#include <list>
#include <string>
#include <ctime>
#include "stdlib.h"
#include "main.h"
#include "parameters.h"
#include "time.h"
#include "math.h" 

using namespace std;

int main()
{

  /*  vector<double>* runparameters;
  vector<std::string>* paths;
  vector<vector<double> >* wakefield_data;

  fileReader(runparameters, paths, wakefield_data, "./run_parameters.txt");
  
  */

  // grab system time for use in output data storage
  
  struct tm *Sys_T = NULL;
  time_t Tval = 0;
  Tval = time(NULL);
  Sys_T = localtime(&Tval); 
    
  // declare pointers to host memory locations where wakefield/final data will be stored
  float *wakefield;
  float *final_ct_distribution;
  float *final_ct;
  float *final_dp;
  float *final_stats;
  
  // character arrays for subsequent directory paths
  char default_path[100];
  char current_path[100];
  
  // used later to store the size of imported dataset
  int wakelines = 0;
  
  // macroparticle size stored as a variable, declared in parameters.h
  int p_size = particle_size;
  
  // allocation of host memory to store final datasets
  final_ct = (float *)malloc(particle_size* sizeof(float));
  final_dp = (float *)malloc(particle_size* sizeof(float));
  final_stats = (float *)malloc(5*iterations*sizeof(float));
  final_ct_distribution = (float *)malloc(2 * NUM_BINS * sizeof(float));
    
  // attempts to create directories corresponding to specified root results folder, system date and current
  // macroparticle size, if they don't already exist.
  
  char* rootdirectory = "/home/lex";

  sprintf(default_path,"%s/%u-%u-%u/%i", rootdirectory,(1900+Sys_T->tm_year) ,(Sys_T->tm_mon+1) , (Sys_T->tm_mday), p_size);

  string system_path = "mkdir -p " + string(default_path);
  system(system_path.c_str());

  strcat(default_path, "/DistributionSummary.txt");
  ofstream summaryfile(default_path);
  
  // creates a new folder for each run of the code, bunch population is increased with each iteration
  for (int beampop=0;beampop<150;beampop++)
    {	
      float mean_ct = 0;
      float mean_dp = 0;
      float mean_sig_ct = 0;
      float mean_sig_dp = 0;
      int track = 0;
      
      sprintf(default_path,"%s/%u-%u-%u/%i/%i", rootdirectory, (1900+Sys_T->tm_year) ,(Sys_T->tm_mon+1) , (Sys_T->tm_mday), p_size, beampop);
      string temppath = "mkdir -p " + string(default_path);
      system(temppath.c_str());
      
      // define bunch population here
      float N0 = (float)(1.0e8 + beampop*5.0e8);
      
      // passes the wakefield size/data and pointers to desired final storage locations in host memory
      // to external CUDA function, as well as the current bunch population of interest. The CUDA function
      // will write to the memory locations indicated by the pointers as they are passed by reference from
      // the main C++ function.
      
      runTest(wakefield, wakelines, final_ct_distribution, final_ct, final_dp, final_stats, N0);
      
      // writes default path to a intermediate variable which is modified depending on where data
      // is being stored
      
      sprintf(current_path,default_path);
      
      // generates a 2D histogram of the dataset for use in programs like Scilab to generate phase space plots.
      // Also dumps parameters for a given dataset to params.txt in the HistoData directory, again for use by
      // Scilab.
      
      GenerateHistogramData(current_path, beampop, final_ct, final_dp);
      
      // output particle list to a file. WARNING: these files can become very large for high macroparticle counts,
      // export only if you need to
      
      //		strcat_s(current_path, "\\particlelist.txt");
      //		ofstream particles(current_path);
      //		for(int i=0;i<particle_size;i++) {particles << final_ct[i] << "\t" << final_dp[i] << endl;}
      //		particles.close();
      
      // output final longitudinal distribution
      
      sprintf(current_path,default_path);
      strcat(current_path, "/bunchlength.txt");
      ofstream ct_dist(current_path);
      for(int i=0;i<NUM_BINS;i++){ct_dist << final_ct_distribution[i] << "\t" << final_ct_distribution[NUM_BINS + i] << endl;}
      ct_dist.close();
      
      // output final bunch statistics, columns correspond to average ct, average dp, average sig_ct, average sig_dp 
      // and average dp kick
      
      sprintf(current_path,default_path);
      strcat(current_path, "/bunchstats.txt");
      ofstream statsfile(current_path);
      for(int i=0;i<iterations;i++)
	{
	  if (i >= iterations - 300)
	    {
	      
	      mean_ct += final_stats[5*i];
	      mean_dp += final_stats[5*i + 1];
	      mean_sig_ct += final_stats[5*i + 2];
	      mean_sig_dp += final_stats[5*i + 3];
	      track++;
	    }
	  
	  statsfile << final_stats[5*i] << "\t" << final_stats[5*i+1] << "\t" << final_stats[5*i+2] << "\t" << final_stats[5*i+3] << "\t" << final_stats[5*i+4] << endl;
	}
      
      statsfile.close();
      
      cout << track << endl;
      mean_ct /= track;
      mean_dp /= track;
      mean_sig_ct /= track;
      mean_sig_dp /= track;
      
      // write data for this bunch population to DistributionSummary.txt
      summaryfile << N0 << "\t" << mean_ct << "\t" << mean_dp << "\t" << mean_sig_ct << "\t" << mean_sig_dp << endl;
    }
  summaryfile.close();

}

void GenerateHistogramData(char *dirname, int turns, float *ct, float *dp)
{
  int z[histo_size][histo_size];
  
  float ct_min = (float)1E10;
  float ct_max = (float)1E-10;
  float dp_min = (float)1E10;
  float dp_max = (float)1E-10;
  
  int matrix_size = histo_size;
  int offset = matrix_size/2;
  char histopath[100] = "";
  char turnnum[100] = "";
  char paramname[100] = "";
  
  string lolpath;

  strcat(histopath, dirname);
  strcat(paramname, dirname);
  strcat(histopath, "/Histdata/");
  strcat(paramname, "/Histdata/params.txt");
  
  lolpath = "mkdir -p " + string(histopath);
  
  system(lolpath.c_str());
  sprintf(turnnum, "%i", turns);
  strcat(turnnum, ".txt");
  strcat(histopath, turnnum);
  
  cout << paramname << endl;

  for (int i=0;i<particle_size;i++)
    {
      if (ct[i] < ct_min) ct_min = ct[i];
      if (ct[i] > ct_max) ct_max = ct[i];
      if (dp[i] < dp_min) dp_min = dp[i];
      if (dp[i] > dp_max) dp_max = dp[i];
    }
  
  // determine width of data
  float ct_abs = fabs(ct_max - ct_min);
  float dp_abs = fabs(dp_max - dp_min);      
  
  // determine midpoint of each axis
  float ct_mid = ct_min + (ct_abs)/2;
  float dp_mid = dp_min + (dp_abs)/2;
  
  ofstream paramfile(paramname);
  paramfile << ct_min << endl;
  paramfile << ct_max << endl;
  paramfile << dp_min << endl;
  paramfile << dp_max << endl;
  paramfile << matrix_size << endl;
  paramfile.close();
  
  for (int u=0;u<matrix_size;u++)
    {
      for (int v=0;v<matrix_size;v++)
	{
	  
	  z[u][v] = 0;
	}
      
    }
  
  
  for(int i=0;i<particle_size;i++)			
    {
      
      float this_ct = ct[i];
      float this_dp = dp[i];
      
      int ctval = (int)(offset + ((this_ct-ct_mid)/(ct_abs))*(matrix_size - 2));
      int dpval = (int)(offset + ((this_dp-dp_mid)/(dp_abs))*(matrix_size - 2));
      
      if (ctval > 0 && dpval > 0 && ctval < (matrix_size - 2) && (dpval < matrix_size - 2))
	{z[ctval][dpval] += 1;}
      
    };
  
  ofstream zFile(histopath);	
  
  for (int u=0;u<matrix_size;u++)
    {
      for (int v=0;v<matrix_size;v++)
	{
	  zFile<<std::setw(10)<<z[u][v];
	}
      
      zFile<<endl;
    }
  
  zFile.close();
}

