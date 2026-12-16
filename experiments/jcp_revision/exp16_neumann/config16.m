function p=config16
p.root=fileparts(mfilename('fullpath'));
p.base=fullfile(p.root,'..','..','..','NEW','summit');
p.data=fullfile(p.root,'run01');
p.src=fullfile(p.base,'programs','dataset_generation');
addpath(p.src,'-end');
p.ef=[.023953 .067097 .098348 .123456 .009 .275];
p.bias={0:10:450,0:10:450,0:10:450,0:10:450,0:10:350,0:10:350};
p.split=fullfile(p.base,'data','derived','offline_dataset_case_audit.csv');
p.channels=["v","x_over_L","log10_Nd_heavy","muL","bias"];
p.py=char(pyenv().Executable);
p.workers=8;
p.jobs=["FNO_50","C_50","MLP_49","UNet_50","DeepONet_46","FNO_1","C_1","FNO_2","C_2"];
end
