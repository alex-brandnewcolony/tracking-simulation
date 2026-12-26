#include <iostream>
#include <fstream>
#include <vector>

using namespace std;

void fileReader(vector<double>* runparameters, vector<string>* profile_data, vector<vector<double> >* wakefield_data, std::string filename);


void fileReader(vector<double>* runparameters, vector<std::string>* profile_data, vector<vector<double> >* wakefield_data, std::string filename)
{

  runparameters = new vector<double>(4,0);
  profile_data = new vector<string>(2,"");
  wakefield_data = new vector<vector<double> > (1,0);

  ifstream fin(filename.c_str());
  double value = 0.0;
  string input;                

  bool parameter_flag = false;

  while(!parameter_flag) 
    {
      getline(fin, input, '\n');    
      char strptr = (*input.begin());

      if ( strptr != '*') 
	{
	  value = atof(input.c_str()); 
	  runparameters->push_back(value);
	}
      if (input == "***")
	{
	  parameter_flag = true;
	}
      
    }
 
  parameter_flag = false;

  while(!parameter_flag) 
    {
      getline(fin, input, '\n');    
      char strptr = (*input.begin());

      if ( strptr != '*') 
	{
	  profile_data->push_back(input);
	}

      if (input == "***")
	{
	  parameter_flag = true;
	}
      
    }
  
  cout << "End of parameter file reached." << endl;

  fin.close();
  
  ifstream wake_in((*profile_data)[2].c_str());
 
  vector<double> workhorse(2,0);
  
  while(!wake_in.eof())
    {
      for(int i=0;i<2;i++)
	{
	  char delimiter;
	  if (i == 1){ delimiter = '\n';}
	  else {delimiter = '\t';}
	  
	  getline(wake_in, input, delimiter);
	  value = atof(input.c_str());
	  workhorse[i] = value;
	}
      
      wakefield_data->push_back(workhorse);
    }

  cout << "Wakefield array size: " << wakefield_data->size() << " elements." << endl;
  
  cout << "End of wakefield data file reached." << endl;

  wake_in.close();

}
