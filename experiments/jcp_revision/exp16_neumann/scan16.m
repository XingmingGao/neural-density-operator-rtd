function scan16(job,smoke)
p=config16;
job=string(job);
if ~smoke
    freeze16(p,"scans",["solve_path16","schedule16","scan16","endpoint16","reference16",...
        "rtd_solve","local_root","network16","call16","features16","transport_frame",...
        "iterate16","rtd_step","rtd_current","rtd_density","rtd_wave","rtd_device","config16"]);
end
if job=="corrected"
    T=table;
    for j=[1 5]
        q=reference16(p,j,smoke);
        T=[T;q]; %#ok<AGROW>
    end
    if smoke
        assert(height(T)==6);
    else
        if height(T)>0, writetable(T,fullfile(p.data,'corrected.csv')); end
        assert(height(T)==107,'Corrected window incomplete: inspect saved attempts.');
    end
    return
end
model=[]; st=[];
if job~="TMM"
    model=network16(job,smoke);
    m=load(fullfile(p.data,'dataset.mat'),'st','X','group','n','id');
    st=m.st;
    ix=find(m.group==3); if smoke, ix=ix(1:3); end
    pred=zeros(numel(ix),136);
    for b=1:128:numel(ix)
        z=b:min(b+127,numel(ix));
        pred(z,:)=call16(model,m.X(ix(z),:,:),st);
    end
    assert(all(isfinite(pred),'all'));
    w=ones(136,1); w([1 end])=.5;
    dif=pred-m.n(ix,:);
    l2=vecnorm(dif,2,2)./vecnorm(m.n(ix,:),2,2);
    charge=abs(dif*w)./(m.n(ix,:)*w);
    if ~smoke
        stats=table(ix,m.id(ix),l2,charge,'VariableNames',{'state','case_id','density_rel','charge_rel'});
        writetable(stats,fullfile(p.data,'models',job,'offline.csv'));
    end
end
coarse=table; fine=table;
for j=1:6
    q=solve_path16(p,j,false,job,model,st,smoke);
    if smoke
        assert(height(q)==3 && all(isfinite(q.residual_V)) && all(isfinite(q.net)));
        disp(q(:,[1 4 7 8 9 10 13 20]));
        return;
    end
    coarse=[coarse;q]; %#ok<AGROW>
end
writetable(coarse,fullfile(p.data,'paths',job+"_coarse.csv"));
for j=[1 5]
    q=solve_path16(p,j,true,job,model,st,false);
    fine=[fine;q]; %#ok<AGROW>
end
assert(height(coarse)==256 && nnz(coarse.stratum=="baseline")==144 && height(fine)==107);
writetable(fine,fullfile(p.data,'paths',job+"_fine.csv"));
fprintf('%s finished: baseline %d/144, all %d/256, fine %d/107\n',job,...
    sum(coarse.converged & coarse.stratum=="baseline"),sum(coarse.converged),sum(fine.converged));
end
