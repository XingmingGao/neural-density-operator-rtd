function smoke_jac21
p=config17; t=load(fullfile(p.original,'dataset.mat'),'st'); st=t.st;
d=rtd_device(p.ef(1)); path=fullfile(p.root,'run06','response','trial');
Q=table;
for job=["FNO_50","C_50","A_50","B_50","AC_50","MLP_49","UNet_50","DeepONet_46"]
    model=network17(job,false);
    for b=[0 300 410]
        s=load(fullfile(path,sprintf('c0_b%03d.mat',b))); U=s.U; V=b/1000;
        [n,D,raw]=network_jac21(model,d,U,V,st);
        assert(isequal(n,max(raw,0)) && ~any(raw==0));
        g=cos(d.x_over_L*3*pi); g=g-g(1);
        % A pure translation changes only the reservoir channel; g changes
        % only the shape. Verify both separately and then in combination.
        dirs=[ones(size(U)),g,g+.7];
        q=nan(1,3); mask=nan(1,3);
        for k=1:3
            u=dirs(:,k); h=1e-4;
            [a,ra]=call16(model,features16(d,U+h*u,V,st),st);
            [z,rz]=call16(model,features16(d,U-h*u,V,st),st);
            diffn=(a-z).'/(2*h);
            mask(k)=nnz((ra>0)~=(rz>0));
            q(k)=norm(D*u-diffn)/norm(D*u);
        end
        row=table(job,b,q(1),q(2),q(3),sum(mask),nnz(raw<0),...
            'VariableNames',{'job','mV','common_shift','shape','both','changes','negative'});
        Q=[Q;row]; %#ok<AGROW>
    end
end
disp(Q);
assert(all(isfinite(Q{:,3:5}),'all') && max(Q{:,3:5},[],'all')<.05);
out=fullfile(p.root,'run06','network');
if ~isfolder(out), mkdir(out); end
writetable(Q,fullfile(out,'derivative_check.csv'));
save16(char(fullfile(out,'pass.mat')),struct('time',datetime('now'),'metrics',Q,...
    'call',fileread(which('network_jac21')),'source',fileread(fullfile(p.root,'nn21.py'))));
end
