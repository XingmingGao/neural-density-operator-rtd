function out=release29(primary,refined,times,out)
% Export only verified, portable paper inputs. Exclude the historical
% amplitude currents and all non-isolated timings from pre-flux reports.
p=config17;
if ~isfolder(out), mkdir(out); end
assert(isempty(dir(fullfile(out,'*.csv'))),'Choose a fresh export folder');
get=@(f) readtable(fullfile(p.root,f),'TextType','string','VariableNamingRule','preserve');
put=@(T,f) writetable(T,fullfile(out,f+".csv"));
assert(isfile(fullfile(primary,'complete.mat')) && isfile(fullfile(refined,'complete.mat')));
data=load(fullfile(times,'complete.mat'));
assert(data.scope=="all" && isequal(data.source,fileread(which('summarize26'))));
if data.batch~=""
    t=readtable(fullfile(times,'sources.csv'),'TextType','string','VariableNamingRule','preserve');
    assert(height(t)==9 && all((t.overlap>0)==startsWith(t.source,"retime_")));
    assert(numel(unique(t.tag+"_"+t.pass))==9);
    t=renamevars(t,["start","end","overlap"],["original_start","original_end","original_overlap_samples"]);
    t.replaced=startsWith(t.source,"retime_");
    put(t,"sources");
end
for f=["timing","by_pass"]
    copyfile(fullfile(times,f+".csv"),out);
end
for f=["groups","seed_means","pairs","ood_groups","ood"]
    copyfile(fullfile(primary,f+".csv"),out);
end
for f=["turn","switches","crossings","case380"]
    copyfile(fullfile(refined,f+".csv"),out);
end
copyfile(fullfile(refined,'ood.csv'),fullfile(out,'extension.csv'));
copyfile(fullfile(refined,'..','refined.csv'),out);
copyfile(fullfile(refined,'..','grid_history.csv'),out);
S=readtable(fullfile(out,'switches.csv'),'TextType','string');
assert(all(S.complete(S.mesh=="fine")) && all(S.drops(S.mesh=="fine")==1 & S.rises(S.mesh=="fine")==1));
T=readtable(fullfile(out,'turn.csv'),'TextType','string');
assert(all(T.current_ok(T.ok==1)));
U=load(fullfile(primary,'..','input_states.mat'));
prof=table((0:135)','VariableNames',{'nm'});
for job=["TMM","FNO_50","C_50","UNet_50"]
    sel=U.M.block=="aa_aitken" & U.M.job==job & U.M.curve==0 & U.M.mV==120;
    assert(nnz(sel)==1 && U.M.has_state(sel));
    d=rtd_device(p.ef(1)); v=transport_frame(d,U.U(:,sel),.12);
    prof.(job)=v/d.ev;
end
put(prof,"profiles120");
put(get('run01/coverage.csv'),"coverage");
report=fullfile(p.root,'run03','reports');
a=dir(fullfile(report,'final_*')); assert(numel(a)==1);
b=fullfile(report,a.name);
copyfile(fullfile(b,'offline.csv'),out);
x=readtable(fullfile(b,'benchmarks.csv'),'TextType','string');
put(removevars(x,["current_ok","s","J","Jrel","ref_s"]),"benchmarks");
x=readtable(fullfile(b,'metrics.csv'),'TextType','string');
put(removevars(x,["J_pairs","J_mean","paired_s","paired_ref_s","paired_ratio_concurrent","all_s","all_ratio_concurrent"]),"costs");
for folder=["main","derivatives"]
    a=dir(fullfile(p.root,'run03','cohorts',folder+"_*")); assert(numel(a)==1);
    z=readtable(fullfile(a.folder,a.name,'seeds.csv'),'TextType','string');
    put(removevars(z,["currents","J_shared","J_mean"]),"seeds_"+folder);
end
for rule=["half","aa","ood"]
    a=dir(fullfile(p.root,'run06','analysis',rule,'*','primary.csv')); assert(numel(a)==1);
    copyfile(fullfile(a.folder,a.name),fullfile(out,"response_"+rule+".csv"));
end
assert(ismember('Jrel',readtable(fullfile(out,'ood.csv')).Properties.VariableNames));
assert(ismember('cosine',readtable(fullfile(out,'response_ood.csv')).Properties.VariableNames));
put(removevars(get('run04/evaluate/models/summary.csv'),["J_pairs","J_mean"]),"training");
for job=["FNO_50","MLP_49"]
    z=get("run05/evaluation/models/"+job+"/summary.csv");
    put(removevars(z,["J_pairs","J_mean"]),"aggregation_"+job);
end
for arm=["classical","ranking","confirmation","original","subset","extras"]
    z=get("run07/"+arm+"/summary.csv");
    put(removevars(z,["Jpairs","all_s","paired_s","J_mean","J_max"]),"panel_"+arm);
end
a=dir(fullfile(p.root,'run03','grid','full','tables_*','metrics.csv')); assert(numel(a)==1);
z=readtable(fullfile(a.folder,a.name),'TextType','string');
put(z(:,["job","stratum","attempts","passed","paired","U_mean","U_median","updates"]),"fine_grid");
fprintf('PAPER_INPUTS_COMPLETE %s\n',out);
end
