function matched18(smoke)
% Same entering potential for every candidate. The TMM path defines this list,
% its history and the reference without inspecting network predictions.
if nargin<1, smoke=false; end
p=config17; src=fullfile(p.root,'run03','ood','full');
s=load(fullfile(p.original,'dataset.mat'),'st'); st=s.st;
root=fullfile(p.root,'run03','matched'); if ~isfolder(root), mkdir(root); end
p.data=root;
freeze16(p,"matched",["matched18","solve17","rtd_step","rtd_wave","rtd_density","rtd_current",...
    "endpoint16","mix17","network16","features16","call16","rtd_device","transport_frame"]);
jobs=["TMM","FNO_50","C_50","FNO_1","C_1","FNO_2","C_2"];
points=[zeros(7,1) (390:10:450)';4*ones(3,1) (330:10:350)'];
sub="full";
if smoke
    sub="trial"; jobs=jobs(1:3); points=points([1,3,8],:);
else
    assert(isfile(fullfile(root,'trial','pass.mat')));
end
out=fullfile(root,sub); if ~isfolder(out), mkdir(out); end
write=fullfile(out,'matched.csv'); T=table;
for job=jobs
    model=[]; key="";
    if job~="TMM"
        model=network16(job,false);
        key=string(fileread(fullfile(p.original,'models',job,'done.json')));
    end
    for j=1:size(points,1)
        c=points(j,1); b=points(j,2); V=b/1000;
        d=rtd_device(p.ef(c+1));
        x=load(fullfile(src,'TMM',"c"+c,sprintf('ood_b%03d.mat',b)));
        a0=x.a; entry=a0.start;
        assert(a0.ef==d.E_f && a0.V==V && a0.rule=="aa_aitken" && a0.route=="tmm");
        prev=load(fullfile(src,'TMM',"c"+c,sprintf('ood_b%03d.mat',a0.from)));
        assert(prev.a.ok && isequal(entry,prev.a.U-(b-a0.from)/1000*d.q*d.ramp));
        ref=load(fullfile(p.original,'corrected',"c"+c,sprintf('b%03d.mat',b)));
        assert(ref.ok && ref.e.V==V && ref.e.current_ok && ref.r4<1e-6 && abs(ref.q4)<1e-5);
        path=char(fullfile(out,job+sprintf('_c%d_b%03d.mat',c,b)));
        if isfile(path)
            z=load(path); assert(isequal(z.a.start,entry) && z.key==key && isequal(z.ref,ref.e));
            row=z.row;
        else
            if job=="TMM"
                a=a0;
            else
                call16(model,features16(d,entry,V,st),st);
                a=solve17(d,V,entry,"aa_aitken","pure",model,st,[]);
            end
            assert(isequal(entry,a.start));
            r=NaN; net=NaN; Urel=NaN; Jrel=NaN; nrel=NaN; J=NaN; left=NaN;
            f=[]; n3=[]; certified=false; finishStatus="not_run"; cost=NaN; calls=NaN;
            postU=NaN; postJ=NaN; integral=NaN;
            if a.ok
                n3=rtd_density(d,a.U,V,3);
                [~,r,net]=rtd_step(d,a.U,n3,"N");
                certified=r<1e-6 && abs(net)<1e-5;
                nrel=norm(a.n-n3)/norm(n3);
                [Urel,Jrel,left]=errors(a.endpoint,ref.e,d.ev);
                if a.endpoint.current_ok, J=a.endpoint.J; end
                if job=="TMM"
                    % Independently recompute conventional high-current states
                    % with the scalar wavefunctions, without selecting a path.
                    n4=rtd_density(d,a.U,V,4);
                    [~,r4,q4]=rtd_step(d,a.U,n4,"N");
                    integral=norm(n3-n4)/norm(n4);
                    a.recheck=struct('r4',r4,'q4',q4,'n4',n4);
                elseif ~smoke
                    f=solve17(d,V,a.U,"aa_aitken","tmm",[],[],[]);
                    finishStatus=f.status; calls=f.TMM; cost=a.seconds+f.seconds;
                    if f.ok, [postU,postJ]=errors(f.endpoint,ref.e,d.ev); end
                end
            end
            row=table(job,c,b,a0.from,a0.status,a.status,a.updates,a.TMM,a.NN,a.seconds,J,ref.e.J,...
                Urel,Jrel,left,nrel,r,net,certified,integral,finishStatus,calls,cost,postU,postJ,...
                'VariableNames',{'job','curve','mV','previous_mV','direct_status','status','updates',...
                'TMM','NN','solve_s','J','independent_J','U_rel','J_rel','left_gap_eV','n_vs_TMM_same_state',...
                'TMM_residual_V','TMM_net','TMM_check','TMM_quadrature_difference','finish_status',...
                'finish_calls','combined_s','after_U_rel','after_J_rel'});
            save16(path,struct('a',a,'finish',f,'key',key,'row',row,'ref',ref.e,'n3',n3));
        end
        T=[T;row]; %#ok<AGROW>
        writetable(T,write);
        fprintf('%s c%d %d mV %s U %.5g J %.5g conventional check %.4g V net %.4g finish %s\n',...
            job,c,b,row.status,row.U_rel,row.J_rel,row.TMM_residual_V,row.TMM_net,row.finish_status);
    end
end
assert(height(T)==numel(jobs)*size(points,1));
save16(char(fullfile(out,'pass.mat')),struct('time',datetime('now'),'smoke',smoke,'points',points,'jobs',jobs));
fprintf('MATCHED_COMPLETE smoke=%d\n',smoke);
end

function [u,j,h]=errors(e,f,ev)
assert(isequal(e.v,e.U-e.U(1)) && isequal(f.v,f.U-f.U(1)));
u=norm(e.v-f.v)/norm(f.v); h=abs(e.U(1)-f.U(1))/ev;
j=NaN; if e.current_ok && f.current_ok, j=abs(e.J/f.J-1); end
end
