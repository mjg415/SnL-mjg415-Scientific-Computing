##importation cell for python packages
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import skewnorm
from joblib import Parallel, delayed


##function cell for numerical simulation
lad=      [1,4,9,21,28,36,51,71,80]
lad_dest= [38,14,31,42,84,44,67,91,100]
snk=      [16,47,49,56,62,64,87,93,95,98]
snk_dest= [6,26,11,53,19,60,24,73,75,78]


def d6(): #die roll [1,6]
    die= np.random.randint(1,7)
    return die


def numerical_run(): #numerical simulation
    num=0
    vector= np.zeros(101+6) #107 length to account for zero and overshoot of d6 rolls
    vector[0]=1
    while vector[100] == 0:
        vector = np.roll(vector, d6())
        vector= vector.tolist()
        spot=int(np.argmax(vector))
        if spot > 100:
            vector[spot]=0
            vector[100]=1
        elif spot in lad:
            vector[spot]=0
            vector[lad_dest[lad.index(spot)]]=1
        elif spot in snk:
            vector[spot]=0
            vector[snk_dest[snk.index(spot)]]=1
        num+=1
    return num


##singular numerical run
numerical_run()


##run cell for n iterations of numerical simulations
iterations= 10000
num_game_lengths=[]


for i in range(0, iterations):
    count=numerical_run()
    num_game_lengths.append(count)
   
print(len(num_game_lengths),"Iterations Complete")


##statistical values calculation cell
num_pop_mean= sum(num_game_lengths)/len(num_game_lengths)


shift=np.array(num_game_lengths)-num_pop_mean
sqr_shift= shift**2


num_pop_var= sum(sqr_shift.tolist())/len(num_game_lengths)


num_pop_std= num_pop_var**0.5


##plotting cell
data_num = np.array(num_game_lengths)


fig, ax = plt.subplots(figsize=(8, 5))


ax.hist(data_num, bins=200, density=True, color="steelblue", edgecolor="white")


x = np.linspace(data_num.min(), data_num.max(), iterations)
a, loc, scale =skewnorm.fit(data_num)
y=skewnorm.pdf(x,a, loc, scale)
ax.plot(x, y, "r-", lw=1)


ax.set_title("Distribution of Numerical Game Lengths")
ax.set_xlabel("No. Rolls")
ax.set_ylabel("Frequency Density")


plt.tight_layout()
plt.show()
print("Mean:",num_pop_mean,"   Variance:",round(num_pop_var,3),"   Standard Deviation:",round(num_pop_std,3))




def transition():
    blank_board= np.zeros((101,101))
    for i in range(0,101):
        for die in range(1,7):
            dest= min(i+die,100) #simulates rolls for player movement
            if dest in lad:
                index= lad.index(dest)
                dest= lad_dest[index]
            elif dest in snk:
                index= snk.index(dest)
                dest = snk_dest[index] #if statements find the transition states and add them
            blank_board[dest, i] += 1/6
    blank_board[100,100]=1 #absorbing win condition


    return blank_board


P= transition()
Q = P[:100, :100]
I= np.identity(100)
IdiffQ= I-Q
IplusQ= I+Q


N= np.linalg.inv(IdiffQ)
AMC_Length = N[:,0].sum()


N_2= np.linalg.matrix_power(IdiffQ, -2) @ (IplusQ)
AMC_TwoMom= N_2[:,0].sum()


AMC_Var= AMC_TwoMom - AMC_Length**2


print("Mean game length AMC: ", round(AMC_Length,3), ", Variance AMC:", round(AMC_Var,3))


##z test for numerical model mean accuracy, 5% significance level
Diff= AMC_Length - num_pop_mean


ErrMean= num_pop_std/ len(num_game_lengths)**0.5


mod_z= np.absolute(Diff)/ErrMean


if mod_z < 1.96:
    print("The z score is", round(mod_z,3), "which is below 1.96. The numerical simulation is acceptably accurate for the mean")
else:
    print("The z score is", round(mod_z,3), "which is not below 1.96. The numerical simulation is an unacceptable model mean")


##asymptotic chi squared test approximated to z for numerical model reliability due to central limit theorem, 5% significance level
chisq= ((len(num_game_lengths)-1)*num_pop_var)/AMC_Var


zvar= np.sqrt(2*chisq)- np.sqrt(2*len(num_game_lengths)-3)  #sqrt(2chisq) - sqrt(2N-3). k = N-1
mod_zvar=np.absolute(zvar)


if mod_zvar < 1.96:
    print("The z score is", round(mod_zvar,3), "which is below 1.96. The numerical simulation is acceptably accurate for the variance")
else:
    print("The z score is", round(mod_zvar,3), "which is not below 1.96. The numerical simulation is an unacceptable model variance")


##cell executes 16 iteration runs in parallel to test reliability. With current presets this will run 1-3 minutes


def iteration_func(_):   #underscore required to accept and ignore any arguments input by joblib, do not remove.
    iterations= 10000
    num_game_lengths=[]


    for i in range(0, iterations):
        count=numerical_run()
        num_game_lengths.append(count)


    arr_len= np.array(num_game_lengths)
    mean= arr_len.mean()
    var= arr_len.var()


    return mean, var


parallel_results = Parallel(n_jobs=8)(delayed(iteration_func)(i) for i in range(16)) #16 x 2 list, 1st column is means 2nd is vars


##grand z score test in order to find numerical model reliability, 5% significance level
parallel_arr= np.array(parallel_results)
mean_space=parallel_arr[:,0]
grand_mean= mean_space.mean()
grand_std= mean_space.std(ddof=1) #sample requires degrees of freedom k=N-ddof


grand_error= grand_std/ len(mean_space.tolist())**0.5
grand_diff= AMC_Length-grand_mean


mod_Z= np.absolute(grand_diff)/grand_error


if mod_Z < 1.96:
    print("The grand z score is", round(mod_Z,3), "which is below 1.96. The numerical simulation is acceptably reliable for a model mean")
else:
    print("The grand z score is", round(mod_Z,3), "which is not below 1.96. The numerical simulation is unreliable for a model mean")


##t test to check the reliability of variance, 5% significance level
var_space=parallel_arr[:,1]
var_mean= var_space.mean()
var_std= var_space.std(ddof=1)  #sample requires degrees of freedom k=N-ddof


var_diff = AMC_Var - var_mean
var_error = var_std/ len(var_space.tolist())**0.5


mod_tvar = np.absolute(var_diff)/ var_error


if mod_tvar < 2.131:
    print("The variance t score is", round(mod_tvar,3), "which is below 2.131. The numerical simulation is acceptably reliable for a model variance")
else:
    print("The variance t score is", round(mod_tvar,3), "which is not below 2.131. The numerical simulation is unreliable for a model variance")
