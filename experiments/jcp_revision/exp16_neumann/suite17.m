function suite17(stage)
% Run in a dedicated -singleCompThread MATLAB process.
p=config17; stage=string(stage);
assert(ismember(stage,["smoke","core","variants"]));
smoke=stage=="smoke";
root=fullfile(p.data,'mixed',stage); if ~isfolder(root), mkdir(root); end
p2=p; p2.data=fullfile(p.data,'mixed');
freeze16(p2,"suite",["suite17","mix17","solve17","fixed17","rtd_step","rtd_density",...
    "rtd_device","rtd_current","rtd_wave","endpoint16","call16","network17","network16","features16","transport_frame"]);
if ~smoke
    assert(isfile(fullfile(p2.data,'smoke','pass.mat')),'Smoke required');
end
z=load(fullfile(p.original,'dataset.mat'),'st');
spec=strings(0,3);
if stage=="variants"
    for name=["FNO_1","C_1","FNO_2","C_2","UNet_50","DeepONet_46",p.jobs]
        spec(end+1,:)=[name "aa_aitken" "pure"]; %#ok<AGROW>
    end
else
    for rule=["aa_aitken","full","aitken","aa"]
        spec=[spec;"TMM" rule "tmm";"FNO_50" rule "pure";"C_50" rule "pure"]; %#ok<AGROW>
    end
    spec(end+1,:)=["TMM","aa_aitken","poly"];
    for name=["FNO_50","C_50"]
        for method=["rank","warm2","warm3","warm4"]
            spec(end+1,:)=[name,"aa_aitken",method]; %#ok<AGROW>
        end
    end
    spec(end+1,:)=["FNO_50","half","gd"];
    for rule=["half","aa_aitken","full","aitken","aa"]
        for method=["dc","cc"]
            spec(end+1,:)=["FNO_50",rule,method]; %#ok<AGROW>
        end
    end
    if smoke
        spec=spec([1:3 4 7 10 13:17 22:26],:);
    end
end
writetable(array2table(spec,'VariableNames',{'model','rule','route'}),fullfile(root,'plan.csv'));
nC=4; nB=36; if smoke, nC=1; nB=3; end
loaded=""; model=[];
for j=1:size(spec,1)
    job=spec(j,1); rule=spec(j,2); route=spec(j,3);
    name=join(spec(j,:),"__"); dir1=fullfile(root,name);
    if ~isfolder(dir1), mkdir(dir1); end
    if job~="TMM" && job~=loaded
        if ismember(job,p.jobs)
            clock=tic;
            while ~isfile(fullfile(p.data,'models',job,'done.json'))
                assert(toc(clock)<86400,'Training not ready'); pause(30);
            end
        end
        model=network17(job,false); loaded=job;
    end
    fprintf('%s %s (%d/%d)\n',char(datetime('now')),name,j,size(spec,1));
    allrows=table; corrections=table;
    for c=0:nC-1
        d=rtd_device(p.ef(c+1)); prev=zeros(size(d.x)); last=0; history=[];
        if job~="TMM", call16(model,features16(d,prev,0,z.st),z.st); end
        if route~="pure", rtd_density(d,prev,0,2); end
        for b=0:10:10*(nB-1)
            V=b/1000;
            file=char(fullfile(dir1,sprintf('c%d_b%03d.mat',c,b)));
            start=prev-(V-last)*d.q*d.ramp;
            if isfile(file)
                saved=load(file); a=saved.a; history=saved.history; fixed=saved.fixed;
                assert(a.ef==d.E_f && a.V==V && isequal(a.start,start) && a.route==route && a.rule==rule);
            else
                [a,history]=solve17(d,V,start,rule,route,model,z.st,history);
                fixed={};
                if rule=="aa_aitken" && route=="pure" && ismember(job,["FNO_50","C_50"])
                    for K=0:3, fixed{K+1}=fixed17(d,a,K); end %#ok<AGROW>
                end
                save16(file,struct('a',a,'history',{history},'fixed',{fixed},'job',job));
            end
            [J,iok]=current(a.endpoint);
            assert(~a.ok || (a.r<1e-6 && abs(a.net)<1e-5 && a.endpoint.v(1)==0));
            if a.ok && route~="pure", assert(a.audit<1e-6 && abs(a.auditNet)<1e-5); end
            if route=="pure", assert(a.TMM==0); end
            if job=="TMM", assert(a.NN==0); end
            row=table(job,rule,route,c,b,last*1000,a.status,a.ok,a.r,a.net,a.updates,a.TMM,a.NN,...
                a.seconds,a.trials,a.kept,a.fallback,J,iok,'VariableNames',{'job','rule','method',...
                'curve','mV','previous_mV','status','ok','residual','net','updates','TMM','NN',...
                'solve_s','trials','kept','fallback','J','current_ok'});
            allrows=[allrows;row]; %#ok<AGROW>
            if a.ok, prev=a.U; last=V; end
            for ix=1:numel(fixed)
                f=fixed{ix}; [J,iok]=current(f.endpoint);
                if f.status=="fixed_budget", assert(f.steps==ix-1 && f.cert_calls==1); end
                row=table(job,c,b,f.K,f.status,f.steps,f.cert_calls,f.strict,f.r,f.net,...
                    a.seconds,f.seconds,f.cert_s,J,iok,'VariableNames',{'job','curve','mV','K','status',...
                    'steps','cert_calls','strict','residual','net','pure_s','correction_s','cert_s','J','current_ok'});
                corrections=[corrections;row]; %#ok<AGROW>
            end
            if smoke
                assert(a.ok && iok,'Unexpected first three outcomes: %s %d',name,b);
                if route=="rank" && b==20, assert(a.NN>=3); end
            end
        end
        fprintf('%s through c%d: %d/%d, TMM %d NN %d\n',name,c,nnz(allrows.ok),height(allrows),sum(allrows.TMM),sum(allrows.NN));
        writetable(allrows,fullfile(dir1,'attempts.csv'));
        if ~isempty(corrections), writetable(corrections,fullfile(dir1,'fixed.csv')); end
    end
end
save16(char(fullfile(root,'pass.mat')),struct('stage',stage,'spec',spec,'count',nB*nC,'time',datetime('now')));
fprintf('SUITE_COMPLETE %s\n',stage);
end

function [J,ok]=current(e)
J=NaN; ok=false;
if ~isempty(e), J=e.J; ok=e.current_ok; end
end
