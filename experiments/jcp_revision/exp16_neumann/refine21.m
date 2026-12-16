function refine21(kind)
% Keep the primary 1e-5 results untouched. Repeat the *whole* matrix at
% smaller steps when the gauge-shift test or a derivative probe differs.
p=config17;
kind=string(kind); assert(ismember(kind,["trial","ood","half","aa"]));
parent=fullfile(p.root,'run06','response');
target=fullfile(p.root,'run06','refine');
if kind=="trial"
    source="ood";
    sites=table([0;0;0],[380;410;450],'VariableNames',{'curve','mV'});
else
    source=kind;
    t=load(fullfile(parent,kind,'complete.mat'),'metrics');
    G=t.metrics;
    flags=max(G{:,["shift_rel","lr_freeze","lr_adapt","mid_adapt"]},[],2)>1e-3;
    sites=G(G.ok & flags,["curve","mV"]);
end
p.data=target;
out=fullfile(target,kind); if ~isfolder(out), mkdir(out); end
freeze16(p,"response",["reference21","refine21","panels21","linear21","frozen21","rtd_step",...
    "rtd_device","rtd_density","rtd_wave","transport_frame"]);
writetable(sites,fullfile(out,'plan.csv'));
T=table;
for i=1:height(sites)
    c=sites.curve(i); b=sites.mV(i);
    s=load(fullfile(parent,source,sprintf('c%d_b%03d.mat',c,b)));
    assert(s.row.ok && s.source==source && s.h==1e-5);
    U=s.U; V=b/1000; d=rtd_device(s.ef); N=numel(U);
    I=eye(N); z0=s.z; mesh=z0.mesh; prev=z0.D;
    fixed=@(u) frozen21(d,u,V,mesh); dense=@(u) rtd_density(d,u,V,3);
    for expn=6:8
        h=10^(-expn);
        path=char(fullfile(out,sprintf('c%d_b%03d_h%d.mat',c,b,expn)));
        if kind=="ood" && c==0 && ismember(b,[380 410 450])
            assert(isfile(fullfile(target,'trial','complete.mat')));
            path=char(fullfile(target,'trial',sprintf('c%d_b%03d_h%d.mat',c,b,expn)));
            assert(isfile(path));
        end
        if isfile(path)
            y=load(path); assert(y.h==h && isequal(y.U,U) && y.source==source);
            row=y.row; z=y.z;
        else
            D=nan(N);
            for j=1:N, D(:,j)=cd(fixed,U,I(:,j),h); end
            z=linear21(d,U,z0.n,D,true);
            % A spatially uniform potential perturbation only moves occupations.
            uniform=cd(fixed,U,ones(N,1),h);
            rel=norm(D*ones(N,1)-uniform)/norm(uniform);
            change=norm(D-prev,2)/norm(D,2);
            ix=[1,d.J2,N]; adapt=nan(N,numel(ix));
            for j=1:numel(ix), adapt(:,j)=cd(dense,U,I(:,ix(j)),h); end
            relcol=vecnorm(D(:,ix)-adapt,2,1)./vecnorm(adapt,2,1);
            % Compare the spectral radius with the independently reintegrated
            % three columns. This is a sensitivity check, not a new reference.
            probe=D; probe(:,ix)=adapt;
            r=linear21(d,U,z0.n,probe,false);
            z.adaptive=adapt; z.probe=ix; z.shift=uniform;
            row=table(source,c,b,h,z0.rho,z.rho,r.rho,z.rho_stopped,z.condJ,change,rel,...
                relcol(1),relcol(2),relcol(3),...
                'VariableNames',{'source','curve','mV','h','rho_primary','rho','rho_probe','rho_stopped',...
                'condJ','matrix_change','shift_rel','left_adapt','interior_adapt','right_adapt'});
            save16(path,struct('U',U,'h',h,'z',z,'row',row,'source',source));
        end
        prev=z.D; T=[T;row]; %#ok<AGROW>
        writetable(T,fullfile(out,'metrics.csv'));
        fprintf('%s c%d b%d h %.0e rho %.7g shift %.2g matrix %.2g adaptive %.2g\n',...
            source,c,b,h,row.rho,row.shift_rel,row.matrix_change,max(row{1,12:14}));
    end
end
save16(char(fullfile(out,'complete.mat')),struct('time',datetime('now'),'T',T,'sites',sites,'kind',kind));
fprintf('REFINEMENT_COMPLETE %s %d sites\n',kind,height(sites));
end

function x=cd(f,u,v,h)
x=(f(u+h*v)-f(u-h*v))/(2*h);
end
